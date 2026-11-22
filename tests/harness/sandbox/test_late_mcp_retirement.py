"""A late MCP owner acknowledges its original generation through real close paths."""

from __future__ import annotations

import asyncio
import json
import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.sandbox.backend import SandboxBackendCapabilities, SandboxBackendStatus
from koder_agent.harness.sandbox.control import (
    Phase,
    SandboxControlRuntime,
    StopResult,
    WorkspaceControl,
)
from koder_agent.harness.sandbox.recovery import save_allocation
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox.sessions import SandboxSessionError
from koder_agent.harness.sandbox_settings import resolve_sandbox_policy
from koder_agent.mcp import MCPServerSet
from tests.harness.sandbox.test_control_retirement import collected


class Server:
    def __init__(self, name, *, delay=0, release=None, resource=None):
        self.name, self.delay, self.release, self.resource = name, delay, release, resource
        self.calls = 0

    async def cleanup(self):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.release is not None:
            await self.release.wait()
        if self.resource is not None:
            self.resource.unlink()


async def make_runtime(tmp_path):
    origin = tmp_path / "project"
    (origin / ".koder").mkdir(parents=True)
    (origin / ".koder/settings.json").write_text(
        json.dumps({"sandbox": {"enabled": True, "version": 1, "backend": "docker"}})
    )
    policy = resolve_sandbox_policy(origin)
    capabilities = SandboxBackendCapabilities(
        supports_host_process_isolation="enforced",
        supports_workspace_isolation="enforced",
        supports_repository_sync="enforced",
        supports_network_policy="enforced",
        supports_protected_paths="enforced",
    )
    controls = SandboxControlRuntime(audit_path=tmp_path / "audit.sqlite")
    runtime = ManagedSandbox(
        origin=origin,
        history=SimpleNamespace(session_id="late-mcp"),
        state=SimpleNamespace(
            policy=policy,
            backend="docker",
            platform_enabled=True,
            backend_statuses=(
                SandboxBackendStatus("docker", available=True, capabilities=capabilities),
            ),
        ),
        allowed_tools=[],
        data_root=tmp_path / "state",
        control_runtime=controls,
    )
    await runtime._start_control(None)
    runtime._save_record = AsyncMock()
    runtime.backend_control.seal = AsyncMock()
    return runtime, controls


async def cleanup(runtime_ref, controls):
    runtime = runtime_ref()
    if runtime is not None:
        await runtime.aclose()
    await controls.aclose()


@pytest.mark.asyncio
async def test_mcp_confirmation_during_closing_is_joined_after_child_stop(tmp_path):
    runtime, controls = await make_runtime(tmp_path)
    runtime_ref = weakref.ref(runtime)
    owner = runtime.control

    async def done():
        pass

    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    child_started, child_release = asyncio.Event(), asyncio.Event()

    async def stop_child():
        child_started.set()
        await child_release.wait()
        return StopResult("confirmed-deleted", "child compute deleted")

    async def persist_child(record):
        (tmp_path / "child-control.json").write_text(json.dumps(record))

    child = WorkspaceControl(
        replace(owner.identity, node_id="child", generation="e" * 32),
        owner.plan,
        audit=owner.audit,
        persist=persist_child,
        terminate=stop_child,
        parent=owner,
    )
    controls.register(child)
    await child.begin_start()
    await child.enter_setup()
    await child.seal_setup(cleanup_processes=done, apply_run_policy=done)
    mcp_release, terminate_returned = asyncio.Event(), asyncio.Event()
    servers = MCPServerSet([Server("late", release=mcp_release)])
    servers.bind_sandbox(runtime)
    deleted = StopResult("confirmed-deleted", "parent compute deleted")
    runtime.workspace = SimpleNamespace(
        emergency_stop=AsyncMock(return_value=deleted),
        emergency_result=deleted,
        aclose=AsyncMock(),
        state_available=True,
    )
    terminate = owner._terminate

    async def observe_termination():
        try:
            return await terminate()
        finally:
            terminate_returned.set()

    owner._terminate = observe_termination
    # Keep the ordering test short; the existing main cases exercise the real 5s wait.
    owner._stop_timeout = 1
    stopping = asyncio.create_task(owner.emergency_stop())
    try:
        await asyncio.wait_for(child_started.wait(), 2)
        await asyncio.wait_for(terminate_returned.wait(), 2)
        assert owner.phase == Phase.CLOSING and child.phase == Phase.CLOSING
        closing_tasks = tuple(runtime._mcp_close_tasks)
        assert closing_tasks and not owner.consumers_closed
        mcp_release.set()
        await asyncio.wait_for(asyncio.gather(*closing_tasks), 1)
        assert servers.is_closed and owner.consumers_closed
        assert owner.phase == Phase.CLOSING and child.phase == Phase.CLOSING
        assert not stopping.done()
        child_release.set()
        result = await asyncio.wait_for(stopping, 2)
        assert result == deleted
        assert owner.identity in controls.closed and child.identity in controls.closed
        assert owner.identity not in controls.pending_cleanup
        record = json.loads((runtime.data_root / "control.json").read_text())
        assert record["phase"] == "CLOSED" and record["consumers_closed"]
        assert record["compute_stop_result"] == record["stop_result"]
    finally:
        mcp_release.set()
        child_release.set()
        await stopping
        await cleanup(runtime_ref, controls)


@pytest.mark.asyncio
async def test_child_finishing_after_parent_stop_timeout_persists_parent_confirmation(tmp_path):
    runtime, controls = await make_runtime(tmp_path)
    runtime_ref = weakref.ref(runtime)
    owner = runtime.control

    async def done():
        pass

    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    child_release = asyncio.Event()

    async def stop_child():
        await child_release.wait()
        return StopResult("confirmed-deleted", "late child compute deleted")

    async def persist_child(record):
        (tmp_path / "late-child-control.json").write_text(json.dumps(record))

    child = WorkspaceControl(
        replace(owner.identity, node_id="late-child", generation="f" * 32),
        owner.plan,
        audit=owner.audit,
        persist=persist_child,
        terminate=stop_child,
        parent=owner,
    )
    controls.register(child)
    await child.begin_start()
    await child.enter_setup()
    await child.seal_setup(cleanup_processes=done, apply_run_policy=done)
    servers = MCPServerSet([Server("closed-before-child")])
    servers.bind_sandbox(runtime)
    deleted = StopResult("confirmed-deleted", "parent compute deleted")
    runtime.workspace = SimpleNamespace(
        emergency_stop=AsyncMock(return_value=deleted),
        emergency_result=deleted,
        aclose=AsyncMock(),
        state_available=True,
    )
    owner._stop_timeout = 0.5
    try:
        result = await owner.emergency_stop()
        assert result == StopResult("unconfirmed", "descendant_stop_unconfirmed")
        assert owner.phase == Phase.CLOSED and child.phase == Phase.CLOSING
        assert servers.is_closed and owner.consumers_closed
        assert owner.compute_stop_result == deleted
        assert owner.identity in controls.pending_cleanup
        child_release.set()
        assert (await child.emergency_stop()).status == "confirmed-deleted"
        assert owner.stop_result == deleted
        assert owner.identity in controls.closed and child.identity in controls.closed
        assert not controls.pending_cleanup
        record = json.loads((runtime.data_root / "control.json").read_text())
        assert record["phase"] == "CLOSED" and record["consumers_closed"]
        assert record["compute_stop_result"] == record["stop_result"]
    finally:
        child_release.set()
        await child.aclose()
        await cleanup(runtime_ref, controls)


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmation", ["stop", "allocation"])
async def test_real_mcp_owner_finishing_after_stop_timeout_retires_original_generation(
    tmp_path, monkeypatch, confirmation
):
    runtime, controls = await make_runtime(tmp_path)
    runtime_ref = weakref.ref(runtime)
    owner = runtime.control
    identity = owner.identity
    release = asyncio.Event()
    compute_file, mcp_file = tmp_path / "compute-resource", tmp_path / "mcp-resource"
    compute_file.write_text(identity.generation)
    mcp_file.write_text(identity.generation)
    servers = MCPServerSet(
        [
            Server("first", delay=1.9),
            Server("second", delay=1.9),
            Server("last", release=release, resource=mcp_file),
        ]
    )
    servers.bind_sandbox(runtime)
    workspace = SimpleNamespace(emergency_result=None, aclose=AsyncMock(), state_available=True)

    async def stop_compute():
        if confirmation == "stop":
            compute_file.unlink()
            result = StopResult("confirmed-deleted", "synthetic compute deleted")
        else:
            result = StopResult("unconfirmed", "synthetic provider result unknown")
        workspace.emergency_result = result
        return result

    workspace.emergency_stop = stop_compute
    runtime.workspace = workspace
    allocation = dict(runtime._allocation_receipts[identity.generation])
    allocation.update(
        request_state="acquired",
        creation_settled=True,
        resource_ids={"container_id": "owned-synthetic-resource"},
    )
    runtime._allocation_receipts[identity.generation] = save_allocation(allocation)
    try:
        result = await owner.emergency_stop()
        assert result.status == "unconfirmed"
        assert not servers.is_closed and not owner.consumers_closed
        assert controls.pending_cleanup[identity] is owner
        assert owner.compute_stop_result.status == (
            "confirmed-deleted" if confirmation == "stop" else "unconfirmed"
        )
        if confirmation == "allocation":
            calls = []

            async def terminate(adapter, generation, **kwargs):
                calls.append(generation)
                compute_file.unlink()
                return StopResult("confirmed-deleted", "synthetic allocation deleted")

            monkeypatch.setattr(
                "koder_agent.harness.sandbox.docker_control.DockerBackendControl.terminate_by_owner",
                terminate,
            )
            results = await runtime.cleanup_saved_allocations()
            assert results[0]["status"] == "confirmed-deleted"
            assert calls == [identity.generation]
            assert owner._allocation_cleanup_receipt is not None
            assert identity in controls.pending_cleanup
        closing_tasks = tuple(runtime._mcp_close_tasks)
        assert closing_tasks
        release.set()
        await asyncio.wait_for(asyncio.gather(*closing_tasks), 3)
        assert servers.is_closed
        assert not runtime._mcp_owners and not runtime._mcp_owner_controls
        assert servers._sandbox_binding is None
        assert owner.consumers_closed and owner.stop_result.status == "confirmed-deleted"
        assert identity in controls.closed and identity not in controls.pending_cleanup
        record = json.loads((runtime.data_root / "control.json").read_text())
        assert record["identity"]["generation"] == identity.generation
        assert record["consumers_closed"] is True
        assert record["stop_result"]["status"] == "confirmed-deleted"
        assert not compute_file.exists() and not mcp_file.exists()
        await runtime.aclose()
        refs = weakref.ref(runtime), weakref.ref(owner), weakref.ref(servers)
        del runtime, owner, servers, stop_compute
        await collected(*refs)
    finally:
        release.set()
        await cleanup(runtime_ref, controls)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["error", "cancel"])
async def test_failed_late_close_acknowledgement_keeps_binding_for_retry(tmp_path, failure):
    runtime, controls = await make_runtime(tmp_path)
    runtime_ref = weakref.ref(runtime)
    owner = runtime.control
    server = Server("one")
    servers = MCPServerSet([server])
    servers.bind_sandbox(runtime)
    owner.compute_stop_result = StopResult("confirmed-deleted", "compute deleted")
    await owner.finish_close(StopResult("unconfirmed", "MCP retirement pending"))
    original = owner._persist
    entered = asyncio.Event()

    async def fail_save(record):
        if record["consumers_closed"]:
            entered.set()
            if failure == "error":
                raise OSError("synthetic control save failed")
            await asyncio.Event().wait()
        await original(record)

    owner._persist = fail_save
    try:
        closing = asyncio.create_task(servers.aclose())
        await asyncio.wait_for(entered.wait(), 2)
        if failure == "cancel":
            closing.cancel()
        with pytest.raises(OSError if failure == "error" else asyncio.CancelledError):
            await closing
        assert servers.is_closed and server.calls == 1
        assert servers._sandbox_binding is runtime
        assert runtime._mcp_owners == [servers]
        assert controls.pending_cleanup[owner.identity] is owner
        assert owner.identity not in controls.closed
        owner._persist = original
        await servers.aclose()
        assert server.calls == 1
        assert servers._sandbox_binding is None and not runtime._mcp_owners
        assert owner.identity in controls.closed
    finally:
        owner._persist = original
        await cleanup(runtime_ref, controls)


@pytest.mark.asyncio
async def test_only_final_same_generation_owner_confirms_consumer_retirement(tmp_path):
    runtime, controls = await make_runtime(tmp_path)
    runtime_ref = weakref.ref(runtime)
    owner = runtime.control
    first, second = MCPServerSet([Server("first")]), MCPServerSet([Server("second")])
    first.bind_sandbox(runtime)
    second.bind_sandbox(runtime)
    owner.compute_stop_result = StopResult("confirmed-deleted", "compute deleted")
    await owner.finish_close(StopResult("unconfirmed", "MCP retirement pending"))
    try:
        with pytest.raises(SandboxSessionError, match="not completed cleanup"):
            await runtime.unregister_mcp_servers(first)
        await first.aclose()
        assert not owner.consumers_closed and owner.identity in controls.pending_cleanup
        await second.aclose()
        assert owner.consumers_closed and owner.identity in controls.closed
    finally:
        await cleanup(runtime_ref, controls)


@pytest.mark.asyncio
async def test_late_old_generation_close_preserves_current_record_and_consumers(tmp_path):
    runtime, controls = await make_runtime(tmp_path)
    runtime_ref = weakref.ref(runtime)
    old = runtime.control
    old_servers = MCPServerSet([Server("old")])
    old_servers.bind_sandbox(runtime)
    old.compute_stop_result = StopResult("confirmed-deleted", "old compute deleted")
    await old.finish_close(StopResult("unconfirmed", "old MCP retirement pending"))
    await runtime._start_control(None)
    current = runtime.control
    current_servers = MCPServerSet([Server("current")])
    current_servers.bind_sandbox(runtime)
    current_record = (runtime.data_root / "control.json").read_bytes()
    try:
        with pytest.raises(ValueError, match="another workspace generation"):
            old_servers.bind_sandbox(runtime)
        await old_servers.aclose()
        assert old.identity in controls.closed
        assert current.phase == Phase.STARTING and not current.consumers_closed
        assert runtime._mcp_owners == [current_servers]
        assert (runtime.data_root / "control.json").read_bytes() == current_record
        archived = json.loads(
            (runtime.data_root / "control-history" / f"{old.identity.generation}.json").read_text()
        )
        assert archived["identity"]["generation"] == old.identity.generation
        assert (
            archived["consumers_closed"]
            and archived["stop_result"]["status"] == "confirmed-deleted"
        )
    finally:
        await cleanup(runtime_ref, controls)


@pytest.mark.asyncio
@pytest.mark.parametrize("unconfirmed", ["compute", "revocation"])
async def test_mcp_close_keeps_other_unconfirmed_responsibilities(tmp_path, unconfirmed):
    runtime, controls = await make_runtime(tmp_path)
    runtime_ref = weakref.ref(runtime)
    owner = runtime.control
    servers = MCPServerSet([Server("one")])
    servers.bind_sandbox(runtime)
    owner.compute_stop_result = StopResult(
        "unconfirmed" if unconfirmed == "compute" else "confirmed-deleted", "synthetic compute"
    )
    if unconfirmed == "revocation":
        owner.lock_reasons.add("revocation_unconfirmed")
    await owner.finish_close(StopResult("unconfirmed", "pending cleanup"))
    try:
        await servers.aclose()
        assert owner.consumers_closed and not runtime._mcp_owners
        assert owner.identity in controls.pending_cleanup
        assert owner.identity not in controls.closed
        assert owner.stop_result.status == "unconfirmed"
    finally:
        await cleanup(runtime_ref, controls)
