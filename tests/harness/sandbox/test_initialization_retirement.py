"""Cancelled initialization owns its cleanup before another generation starts."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from koder_agent.harness.sandbox.backend import SandboxBackendCapabilities, SandboxBackendStatus
from koder_agent.harness.sandbox.control import (
    Phase,
    SandboxControlRuntime,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox_settings import resolve_sandbox_policy


@pytest_asyncio.fixture
async def initializing(tmp_path, monkeypatch):
    from koder_agent.harness.sandbox import sdk_binding

    origin = tmp_path / "project"
    (origin / ".koder").mkdir(parents=True)
    (origin / ".koder/settings.json").write_text(
        json.dumps({"sandbox": {"enabled": True, "version": 1, "backend": "docker"}})
    )
    monkeypatch.chdir(origin)
    policy = resolve_sandbox_policy(origin)
    capabilities = SandboxBackendCapabilities(
        supports_host_process_isolation="enforced",
        supports_workspace_isolation="enforced",
        supports_repository_sync="enforced",
        supports_network_policy="enforced",
        supports_protected_paths="enforced",
    )
    state = SimpleNamespace(
        policy=policy,
        backend="docker",
        platform_enabled=True,
        backend_statuses=(
            SandboxBackendStatus("docker", available=True, capabilities=capabilities),
        ),
    )
    controls = SandboxControlRuntime(audit_path=tmp_path / "audit.sqlite")
    runtime = ManagedSandbox(
        origin=origin,
        history=SimpleNamespace(session_id="cancel-retry"),
        state=state,
        allowed_tools=[],
        data_root=tmp_path / "state",
        control_runtime=controls,
    )
    entered = asyncio.Queue()

    async def wait_for_storage(*args, **kwargs):
        await entered.put(runtime.control)
        await asyncio.Event().wait()

    monkeypatch.setattr(sdk_binding.SnapshotStore, "from_config", wait_for_storage)
    yield runtime, entered
    await runtime.aclose()
    await controls.aclose()


@pytest.mark.asyncio
async def test_cancelled_initialization_retires_old_control_before_retry(initializing):
    runtime, entered = initializing
    first = asyncio.create_task(runtime.prepare())
    old = await asyncio.wait_for(entered.get(), 2)
    old_adapter = runtime.backend_control
    old_adapter.aclose = AsyncMock(wraps=old_adapter.aclose)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert old.phase == Phase.CLOSED
    assert old._timer.done()
    assert old.stop_result.status == "confirmed-deleted"
    old_adapter.aclose.assert_awaited_once()
    assert not runtime.closed

    second = asyncio.create_task(runtime.prepare())
    current = await asyncio.wait_for(entered.get(), 2)
    try:
        assert current.identity.generation != old.identity.generation
        # A retained callback cannot accidentally act on a later generation.
        assert await old._terminate() == old.stop_result
        assert not runtime.closed
        assert not second.done()
        assert current.phase == Phase.STARTING
    finally:
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second


@pytest.mark.asyncio
async def test_initialization_stop_never_reopens_the_runtime(initializing):
    runtime, entered = initializing
    preparing = asyncio.create_task(runtime.prepare())
    control = await asyncio.wait_for(entered.get(), 2)
    await control.emergency_stop("stop_requested")
    with pytest.raises(asyncio.CancelledError):
        await preparing
    assert runtime.closed
    with pytest.raises(RuntimeError, match="closed"):
        await runtime.prepare()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_failed_recovery_preparation_releases_parent_child_ownership(
    initializing, monkeypatch, cancelled
):
    from koder_agent.harness.sandbox.docker_control import DockerBackendControl

    runtime, _entered = initializing
    controls = runtime.control_runtime
    plan = runtime._declared_execution_plan()
    parent = WorkspaceControl(
        WorkspaceIdentity(controls.runtime_id, "parent", "main", "a" * 32),
        plan,
        audit=controls.audit_for(plan.config.audit),
        persist=AsyncMock(),
        terminate=AsyncMock(return_value=StopResult("confirmed-deleted", "parent-cleanup")),
    )
    controls.register(parent)
    await parent.begin_start()
    await parent.enter_setup()
    await parent.seal_setup(cleanup_processes=AsyncMock(), apply_run_policy=AsyncMock())
    runtime.authority_parent = SimpleNamespace(
        policy=runtime.policy, prepare=AsyncMock(), control=parent
    )
    entered = asyncio.Event()

    async def fail_recovery(*args, **kwargs):
        entered.set()
        if cancelled:
            await asyncio.Event().wait()
        raise RuntimeError("synthetic recovery failure")

    monkeypatch.setattr(DockerBackendControl, "prepare_recovery", fail_recovery)
    task = asyncio.create_task(runtime._start_control({}))
    await entered.wait()
    child = runtime.control
    assert child in parent.children
    assert controls.workspaces[child.identity] is child
    if cancelled:
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancelled else RuntimeError):
        await task
    await runtime.aclose()
    assert child.identity in controls.closed
    assert child not in parent.children
    assert child._ancestor_revoked not in parent._revokers


@pytest.mark.asyncio
async def test_confirmed_compute_delete_does_not_hide_failed_mcp_close(initializing):
    runtime, _entered = initializing
    await runtime._start_control(None)
    owner = runtime.control
    deleted = StopResult("confirmed-deleted", "compute-deleted")
    runtime.workspace = SimpleNamespace(
        aclose=AsyncMock(), emergency_result=deleted, state_available=True
    )
    runtime.backend_control.seal = AsyncMock()
    runtime.backend_control.closed_result = AsyncMock(return_value=deleted)
    runtime._save_record = AsyncMock()
    mcp = SimpleNamespace(
        is_closed=False, aclose=AsyncMock(side_effect=RuntimeError("MCP close failed"))
    )
    runtime.register_mcp_servers(mcp)
    try:
        with pytest.raises(RuntimeError, match="MCP close failed"):
            await runtime._close_resources()
        assert owner.stop_result.status == "unconfirmed"
        assert not owner.consumers_closed
        assert runtime.control_runtime.pending_cleanup[owner.identity] is owner
        assert owner.identity not in runtime.control_runtime.closed
    finally:
        mcp.is_closed = True
        mcp.aclose = AsyncMock()
        await runtime.aclose()


@pytest.mark.asyncio
async def test_initialization_retry_waits_for_owned_workspace_cleanup(initializing):
    runtime, entered = initializing
    preparing = asyncio.create_task(runtime.prepare())
    control = await asyncio.wait_for(entered.get(), 2)
    closing, released = asyncio.Event(), asyncio.Event()

    async def close_workspace():
        closing.set()
        await released.wait()

    runtime.workspace = SimpleNamespace(
        emergency_stop=AsyncMock(return_value=StopResult("confirmed-deleted", "deleted")),
        aclose=close_workspace,
    )
    preparing.cancel()
    try:
        await asyncio.wait_for(closing.wait(), 2)
        assert control.phase == Phase.CLOSED
        assert control._timer.done()
        with pytest.raises(RuntimeError, match="closed"):
            await runtime.prepare()
        assert not preparing.done()
    finally:
        released.set()
        with pytest.raises(asyncio.CancelledError):
            await preparing
    assert not runtime.closed
    assert runtime.workspace is None


@pytest.mark.asyncio
async def test_unconfirmed_cancelled_compute_prevents_retry(initializing):
    runtime, entered = initializing
    preparing = asyncio.create_task(runtime.prepare())
    control = await asyncio.wait_for(entered.get(), 2)
    runtime.workspace = SimpleNamespace(
        emergency_stop=AsyncMock(return_value=StopResult("unconfirmed", "provider-timeout")),
        aclose=AsyncMock(),
    )
    preparing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await preparing
    assert control.phase == Phase.CLOSED
    assert control.stop_result.status == "unconfirmed"
    assert runtime.closed
    with pytest.raises(RuntimeError, match="closed"):
        await runtime.prepare()
    # The fixture has no actual compute or file snapshot to close again.
    runtime.workspace = None
