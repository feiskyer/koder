"""Closed generations release process-owned objects without losing cleanup responsibility."""

from __future__ import annotations

import asyncio
import gc
import json
import threading
import weakref
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
import pytest_asyncio

from koder_agent.harness.sandbox.config import SandboxConfigV1, parse_sandbox_config
from koder_agent.harness.sandbox.control import (
    ControlDeniedError,
    ExecutionPlan,
    Phase,
    SandboxControlRuntime,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate
from koder_agent.harness.sandbox.proxy import ProxyServer
from koder_agent.harness.sandbox.recovery import (
    cleanup_allocations,
    load_allocation_generation,
    load_allocations,
    save_allocation,
)
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from tests.harness.sandbox.test_egress import (
    MemoryVault,
    binding,
    loopback,
    network,
    upstream,
)
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts


async def done():
    pass


class ComputeOwner:
    """Synthetic compute responsibility with actual durable control records."""

    def __init__(self, path, status="confirmed-deleted"):
        self.path = path
        self.status = status
        self.fail_persist = False
        self.payload = bytearray(128 * 1024)

    async def persist(self, record):
        if self.fail_persist:
            raise OSError("synthetic storage failure")
        self.path.write_text(json.dumps(record))

    async def terminate(self):
        return StopResult(self.status, "synthetic compute owner")


@pytest_asyncio.fixture
async def controls(tmp_path):
    runtime = SandboxControlRuntime(audit_path=tmp_path / "audit.sqlite")
    try:
        yield runtime
    finally:
        await runtime.aclose()


async def create(
    controls, tmp_path, generation, *, parent=None, status="confirmed-deleted", config=None
):
    config = config or SandboxConfigV1()
    compute = ComputeOwner(tmp_path / f"{generation}.json", status)
    owner = WorkspaceControl(
        WorkspaceIdentity(controls.runtime_id, "session", generation, generation),
        ExecutionPlan("synthetic", "policy", config, "ForcedProxy"),
        audit=controls.audit_for(config.audit),
        persist=compute.persist,
        terminate=compute.terminate,
        parent=parent,
    )
    controls.register(owner)
    await owner.begin_start()
    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    return owner, compute


async def collected(*refs):
    # Let completed timers/socket tasks release their frames before inspecting reachability.
    async with asyncio.timeout(3):
        while any(ref() is not None for ref in refs):
            await asyncio.sleep(0.01)
            gc.collect()


def saved_allocation(owner, tmp_path):
    record = {
        "version": 1,
        **asdict(owner.identity),
        "backend": owner.plan.backend,
        "origin": str(tmp_path / "project"),
        "settings_origin": str(tmp_path / "project"),
        "root_session_id": owner.identity.session_id,
        "data_root": str(tmp_path / "allocations" / owner.identity.generation),
        "policy_digest": owner.plan.policy_digest,
        "request_state": "acquired",
        "creation_settled": True,
        "cleanup_requested": True,
        "resource_ids": {"synthetic_file": str(tmp_path / "native-resource")},
        "stop_result": None,
    }
    Path(record["origin"]).mkdir(exist_ok=True)
    Path(record["resource_ids"]["synthetic_file"]).write_text(owner.identity.generation)
    return save_allocation(record)


def cleanup_scope(record):
    return {
        "settings_origin": Path(record["settings_origin"]),
        "root_session_id": record["root_session_id"],
    }


def native_cleanup(monkeypatch, record):
    calls = []

    class Adapter:
        async def terminate_by_owner(self, generation, *, creation_settled, expected_context):
            assert generation == record["generation"]
            assert creation_settled
            calls.append(generation)
            Path(record["resource_ids"]["synthetic_file"]).unlink()
            return StopResult("confirmed-deleted", "owned test resource deleted")

        async def aclose(self):
            pass

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.backend_control.backend_control_for", lambda plan: Adapter()
    )
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["explicit", "observer"])
async def test_persisted_allocation_cleanup_retires_pending_control(
    controls, tmp_path, monkeypatch, entrypoint
):
    owner, compute = await create(controls, tmp_path, "a" * 32, status="unconfirmed")
    owner.consumers_closed = True
    await owner.aclose()
    record = saved_allocation(owner, tmp_path)
    calls = native_cleanup(monkeypatch, record)
    identity = owner.identity
    refs = weakref.ref(owner), weakref.ref(compute)
    if entrypoint == "explicit":
        sandbox = object.__new__(ManagedSandbox)
        sandbox.control_runtime = controls
        sandbox.settings_origin = Path(record["settings_origin"])
        sandbox.root_session_id = record["root_session_id"]
        sandbox.history = SimpleNamespace(session_id=identity.session_id)
        sandbox.node_id = identity.node_id
        sandbox.allocation_issue = None
        result = await sandbox.cleanup_saved_allocations()
        assert result[0]["status"] == "confirmed-deleted"
    else:
        await asyncio.wait_for(controls.watch_allocations(cleanup_scope(record)), 5)
    assert calls == [identity.generation]
    assert not Path(record["resource_ids"]["synthetic_file"]).exists()
    archived = load_allocation_generation(Path(record["data_root"]), identity.generation)
    assert archived["request_state"] == "deleted" and archived["creation_settled"]
    assert load_allocations(**cleanup_scope(record)) == []
    assert identity in controls.closed and identity not in controls.pending_cleanup
    assert json.loads(compute.path.read_text())["stop_result"]["status"] == "confirmed-deleted"
    del owner, compute
    await collected(*refs)


@pytest.mark.asyncio
@pytest.mark.parametrize("unfinished", ["mcp", "revoker"])
async def test_compute_cleanup_does_not_confirm_other_cleanup(
    controls, tmp_path, monkeypatch, unfinished
):
    owner, _ = await create(controls, tmp_path, "b" * 32, status="unconfirmed")
    owner.consumers_closed = unfinished != "mcp"
    if unfinished == "revoker":
        owner.lock_reasons.add("revocation_unconfirmed")
    await owner.aclose()
    record = saved_allocation(owner, tmp_path)
    calls = native_cleanup(monkeypatch, record)
    await cleanup_allocations(
        on_cleanup=controls.confirm_allocation_cleanup, **cleanup_scope(record)
    )
    assert calls == [owner.identity.generation]
    assert owner.identity in controls.pending_cleanup
    assert owner.identity not in controls.closed
    assert owner.stop_result.status == "unconfirmed"
    assert owner._allocation_cleanup_receipt["request_state"] == "deleted"


@pytest.mark.asyncio
async def test_later_consumer_close_joins_previously_confirmed_compute_deletion(
    controls, tmp_path, monkeypatch
):
    owner, compute = await create(controls, tmp_path, "e" * 32, status="unconfirmed")
    await owner.aclose()
    record = saved_allocation(owner, tmp_path)
    calls = native_cleanup(monkeypatch, record)
    await cleanup_allocations(
        on_cleanup=controls.confirm_allocation_cleanup, **cleanup_scope(record)
    )
    assert owner.stop_result.status == "unconfirmed"
    # Normal close may finish its MCP retirement after the allocation observer.
    owner.consumers_closed = True
    await owner.finish_close(owner.stop_result)
    assert calls == [owner.identity.generation]
    assert owner.identity in controls.closed
    assert owner._allocation_cleanup_receipt is None
    assert json.loads(compute.path.read_text())["consumers_closed"] is True


@pytest.mark.asyncio
async def test_deleted_allocation_save_retry_never_repeats_backend_cleanup(
    controls, tmp_path, monkeypatch
):
    owner, compute = await create(controls, tmp_path, "c" * 32, status="unconfirmed")
    owner.consumers_closed = True
    await owner.aclose()
    record = saved_allocation(owner, tmp_path)
    calls = native_cleanup(monkeypatch, record)
    compute.fail_persist = True
    with pytest.raises(OSError, match="synthetic storage failure"):
        await cleanup_allocations(
            on_cleanup=controls.confirm_allocation_cleanup, **cleanup_scope(record)
        )
    assert owner.identity in controls.pending_cleanup
    assert load_allocations(**cleanup_scope(record)) == []
    compute.fail_persist = False
    await controls.watch_allocations(cleanup_scope(record))
    assert calls == [owner.identity.generation]
    assert owner.identity in controls.closed
    assert owner._allocation_cleanup_receipt is None


@pytest.mark.asyncio
async def test_cancelled_cleanup_joins_durable_deletion_notification(
    controls, tmp_path, monkeypatch
):
    from koder_agent.harness.sandbox import recovery

    owner, _ = await create(controls, tmp_path, "9" * 32, status="unconfirmed")
    owner.consumers_closed = True
    await owner.aclose()
    record = saved_allocation(owner, tmp_path)
    calls = native_cleanup(monkeypatch, record)
    saved, release = threading.Event(), threading.Event()
    original = recovery.save_allocation

    def pause_after_delete(value):
        result = original(value)
        if result["request_state"] == "deleted":
            saved.set()
            assert release.wait(5)
        return result

    monkeypatch.setattr(recovery, "save_allocation", pause_after_delete)
    task = asyncio.create_task(
        cleanup_allocations(on_cleanup=controls.confirm_allocation_cleanup, **cleanup_scope(record))
    )
    try:
        async with asyncio.timeout(3):
            while not saved.is_set():
                await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == [owner.identity.generation]
    assert owner.identity in controls.closed
    assert owner.identity not in controls.pending_cleanup
    assert load_allocations(**cleanup_scope(record)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("runtime_id", "other-runtime"),
        ("session_id", "other-session"),
        ("node_id", "other-node"),
        ("generation", "f" * 32),
        ("backend", "other-backend"),
        ("creation_settled", False),
        ("request_state", "unconfirmed"),
    ],
)
async def test_cleanup_receipt_cannot_retire_another_owner(controls, tmp_path, field, value):
    owner, _ = await create(controls, tmp_path, "d" * 32, status="unconfirmed")
    owner.consumers_closed = True
    await owner.aclose()
    record = saved_allocation(owner, tmp_path)
    record.update(
        request_state="deleted",
        stop_result={"status": "confirmed-deleted", "reason": "synthetic deletion"},
    )
    record[field] = value
    await controls.confirm_allocation_cleanup(record)
    assert owner.identity in controls.pending_cleanup
    assert owner.identity not in controls.closed
    assert owner._allocation_cleanup_receipt is None


@pytest.mark.asyncio
async def test_repeated_closed_generations_keep_only_value_history(controls, tmp_path):
    refs = []
    for index in range(16):
        owner, compute = await create(controls, tmp_path, f"generation-{index}")
        refs.extend((weakref.ref(owner), weakref.ref(compute)))
        identity, admission = owner.identity, owner.capture()
        if index % 2:
            await owner.begin_close()
            await owner.finish_close(StopResult("confirmed-deleted", "normal close"))
        else:
            await owner.emergency_stop()
        await owner.aclose()
        assert not owner.model_allowed
        with pytest.raises(ControlDeniedError):
            owner.recheck(admission)
        saved = json.loads(compute.path.read_text())
        assert saved["phase"] == "CLOSED"
        assert saved["stop_result"]["status"] == "confirmed-deleted"
        assert identity not in controls.workspaces
        assert identity not in controls.pending_cleanup
        summary = controls.closed[identity]
        assert summary.identity == identity
        assert summary.stop_result == owner.stop_result
        # The public summary is JSON-compatible value data, without callbacks/config/resources.
        assert (
            json.loads(json.dumps(asdict(summary)))["identity"]["generation"] == identity.generation
        )
    del owner, compute
    await collected(*refs)
    assert not controls.workspaces and not controls.pending_cleanup
    assert len(controls.closed) == 16
    assert await controls.stop_all() == []


@pytest.mark.asyncio
async def test_closed_child_detaches_without_weakening_live_sibling_revocation(controls, tmp_path):
    parent, _ = await create(controls, tmp_path, "parent")
    sibling, _ = await create(controls, tmp_path, "sibling", parent=parent)
    child, compute = await create(controls, tmp_path, "child", parent=parent)
    refs = weakref.ref(child), weakref.ref(compute)
    child_identity = child.identity
    await child.aclose()
    del child, compute
    await collected(*refs)
    assert parent.children == {sibling}
    assert controls.closed[child_identity].parent_identity == parent.identity
    sibling.require_model()
    parent.revoke_access("parent revoked")
    assert "ancestor_revoked" in sibling.lock_reasons
    assert not sibling.model_allowed
    assert len(parent._revokers) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["unconfirmed", "retained", "intentionally-paused"])
async def test_unsettled_resource_owner_is_retained_until_confirmed(controls, tmp_path, status):
    owner, compute = await create(controls, tmp_path, status, status=status)
    refs = weakref.ref(owner), weakref.ref(compute)
    identity = owner.identity
    await owner.aclose()
    del owner, compute
    gc.collect()
    assert all(ref() is not None for ref in refs)
    assert identity not in controls.workspaces and identity not in controls.closed
    pending = controls.pending_cleanup[identity]
    assert pending.stop_result.status == status
    with pytest.raises(ControlDeniedError):
        pending.capture()
    await pending.finish_close(StopResult("confirmed-deleted", "explicit reconciliation"))
    del pending
    await collected(*refs)
    assert identity not in controls.pending_cleanup
    assert controls.closed[identity].stop_result.reason == "explicit reconciliation"


@pytest.mark.asyncio
async def test_failed_close_record_stays_pending_until_durable_retry(controls, tmp_path):
    owner, compute = await create(controls, tmp_path, "persist-failure")
    compute.fail_persist = True
    result = await owner.emergency_stop()
    assert result.status == "confirmed-deleted"
    assert owner.identity in controls.pending_cleanup
    assert owner.identity not in controls.closed
    assert "recovery_write_failed" in owner.lock_reasons
    compute.fail_persist = False
    await owner.finish_close(result)
    assert owner.identity not in controls.pending_cleanup
    assert owner.identity in controls.closed
    assert json.loads(compute.path.read_text())["phase"] == "CLOSED"


@pytest.mark.asyncio
async def test_parent_retains_unconfirmed_descendant_responsibility(controls, tmp_path):
    parent, _ = await create(controls, tmp_path, "parent-pending")
    child, _ = await create(
        controls, tmp_path, "child-pending", parent=parent, status="unconfirmed"
    )
    await parent.begin_close()
    await parent.finish_close(StopResult("confirmed-deleted", "parent compute deleted"))
    assert parent.identity in controls.pending_cleanup
    await child.aclose()
    assert parent.children == {child}
    assert child.identity in controls.pending_cleanup
    await child.finish_close(StopResult("confirmed-deleted", "late deletion confirmed"))
    assert not controls.pending_cleanup and not controls.workspaces
    assert parent.identity in controls.closed and child.identity in controls.closed


@pytest.mark.asyncio
async def test_stop_all_preserves_failed_descendant_result(controls, tmp_path):
    parent, _ = await create(controls, tmp_path, "stop-parent")
    child, _ = await create(controls, tmp_path, "stop-child", parent=parent, status="unconfirmed")
    sibling, _ = await create(controls, tmp_path, "stop-sibling", parent=parent)
    results = await controls.stop_all()
    assert len(results) == 3
    assert parent.stop_result == StopResult("unconfirmed", "descendant_stop_unconfirmed")
    assert child.stop_result.status == "unconfirmed"
    assert sibling.identity in controls.closed
    assert set(controls.pending_cleanup) == {parent.identity, child.identity}
    assert not controls.workspaces
    for owner in (parent, child, sibling):
        await owner.aclose()
        with pytest.raises(ControlDeniedError):
            owner.capture()


@pytest.mark.asyncio
async def test_retired_identity_cannot_be_registered_again(controls, tmp_path):
    owner, compute = await create(controls, tmp_path, "old-identity")
    await owner.aclose()
    duplicate = WorkspaceControl(
        owner.identity,
        owner.plan,
        audit=owner.audit,
        persist=compute.persist,
        terminate=compute.terminate,
    )
    try:
        with pytest.raises(ValueError, match="already registered"):
            controls.register(duplicate)
        with pytest.raises(ControlDeniedError):
            owner.capture()
    finally:
        await duplicate.aclose()


@pytest.mark.asyncio
async def test_real_proxy_and_idle_credential_watch_release_closed_owner(
    controls, tmp_path, tls_contexts, monkeypatch
):
    from koder_agent.harness.sandbox import egress

    monkeypatch.setattr(egress, "_CREDENTIAL_CHECK_INTERVAL", 0.01)

    class ObservedVault(MemoryVault):
        def __init__(self):
            super().__init__()
            self.checked = 0

        async def check_revisions(self, expected):
            self.checked += 1
            await super().check_revisions(expected)

    vault = ObservedVault()
    gate = EgressGate(vault, ssl_context=tls_contexts[1], resolver=loopback)
    proxy = ProxyServer(gate)
    try:
        endpoint = urlsplit(await proxy.start())
        async with upstream(tls_contexts[0]) as (port, seen):
            config = parse_sandbox_config(
                {
                    "version": 1,
                    "enabled": True,
                    "network": network(port),
                    "credentials": {"bindings": [binding(kind="host_auth")]},
                }
            )
            owner, compute = await create(controls, tmp_path, "proxy-owner", config=config)
            refs = weakref.ref(owner), weakref.ref(compute)
            access = await gate.prepare_phase_access(owner)
            reader, writer = await asyncio.open_connection(endpoint.hostname, endpoint.port)
            writer.write(
                (
                    f"GET https://api.test:{port}/items HTTP/1.1\r\n"
                    f"Host: api.test:{port}\r\n"
                    f"Proxy-Authorization: {access.proxy_authorization}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode()
            )
            await writer.drain()
            response = await asyncio.wait_for(reader.read(), 3)
            assert response.startswith(b"HTTP/1.1 200") and response.endswith(b"ok")
            assert len(seen) == 1
            assert dict(seen[0][0].headers)[b"authorization"] == b"Bearer private-sentinel"
            writer.close()
            await writer.wait_closed()
            checked = vault.checked
            async with asyncio.timeout(3):
                while vault.checked <= checked:
                    await asyncio.sleep(0.01)
            assert gate._credential_watch is not None and not gate._credential_watch.done()
            await owner.aclose()
            assert owner.phase == Phase.CLOSED
            with pytest.raises(EgressDeniedError, match="invalid_proxy_credential"):
                gate.authorize_proxy(access.proxy_authorization)
            del owner, compute
            await collected(*refs)
            assert not gate._locks and not gate._states and not proxy._owners
            assert not proxy._connections
    finally:
        directory = proxy._directory
        await proxy.aclose()
        await gate.aclose()
        assert directory is None or not directory.exists()
