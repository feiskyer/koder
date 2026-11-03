from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
import pytest_asyncio

from koder_agent.harness.sandbox.audit import AuditEvent, AuditUnavailableError, EventLog
from koder_agent.harness.sandbox.config import SandboxConfigV1, SandboxLimits
from koder_agent.harness.sandbox.control import (
    ControlDeniedError,
    ExecutionPlan,
    Phase,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)


async def done():
    pass


@pytest_asyncio.fixture
async def owner(tmp_path):
    logs = []
    audit = EventLog(tmp_path / "audit.sqlite")

    async def persist(data):
        logs.append(data)

    async def terminate():
        return StopResult("confirmed-deleted", "test")

    control = WorkspaceControl(
        WorkspaceIdentity("runtime", "session", "node", "generation"),
        ExecutionPlan("test", "policy", SandboxConfigV1(), "HostToolsOnly"),
        audit=audit,
        persist=persist,
        terminate=terminate,
    )
    control.test_records = logs
    yield control
    await control.emergency_stop()
    if control._timer is not None:
        await control._timer
    await audit.aclose()


async def prepare(owner):
    await owner.begin_start()
    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)


@pytest.mark.asyncio
async def test_import_audit_is_durable_before_backend_start(owner):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox

    await owner.begin_start()
    runtime = object.__new__(ManagedSandbox)
    runtime.control = owner
    runtime.prepared = SimpleNamespace(input_deadline=None)
    runtime._mark_allocation_requested = AsyncMock()
    session = object()

    async def start():
        rows = await owner.audit.recent(owner.identity.owner_id, owner.identity.generation)
        assert [(row["kind"], row["result"]) for row in rows if row["kind"] == "file_import"] == [
            ("file_import", "begin")
        ]
        runtime._mark_allocation_requested.assert_awaited_once()
        return session

    runtime.workspace = SimpleNamespace(start=start)
    assert await runtime._start_workspace(False) is session
    rows = await owner.audit.recent(owner.identity.owner_id, owner.identity.generation)
    imports = [row for row in rows if row["kind"] == "file_import"]
    assert {row["result"] for row in imports} == {"begin", "success"}
    assert {row["reason"] for row in imports} == {"manifest_materialization"}


@pytest.mark.asyncio
async def test_import_audit_failure_does_not_allocate_compute(owner, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox

    await owner.begin_start()
    runtime = object.__new__(ManagedSandbox)
    runtime.control = owner
    runtime.prepared = SimpleNamespace(input_deadline=None)
    runtime._mark_allocation_requested = AsyncMock()
    runtime.workspace = SimpleNamespace(start=AsyncMock())
    with monkeypatch.context() as patch:
        patch.setattr(
            owner.audit, "emit", AsyncMock(side_effect=AuditUnavailableError("disk full"))
        )
        with pytest.raises(AuditUnavailableError):
            await runtime._start_workspace(True)
    runtime.workspace.start.assert_not_awaited()
    runtime._mark_allocation_requested.assert_not_awaited()


@pytest.mark.asyncio
async def test_input_transfer_deadline_returns_unknown_before_model_admission(owner):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from koder_agent.harness.sandbox.config import InputLimits
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox

    owner.plan = replace(
        owner.plan,
        config=replace(
            owner.plan.config,
            limits=replace(owner.limits, inputs=InputLimits(timeout_seconds=0.02)),
        ),
    )
    await owner.begin_start()
    runtime = object.__new__(ManagedSandbox)
    runtime.control = owner
    runtime.prepared = SimpleNamespace(input_deadline=None)
    runtime._mark_allocation_requested = AsyncMock()

    async def blocked():
        await asyncio.Event().wait()

    runtime.workspace = SimpleNamespace(start=blocked)
    with pytest.raises(TimeoutError):
        await runtime._start_workspace(False)
    rows = await owner.audit.recent(owner.identity.owner_id, owner.identity.generation)
    assert {row["result"] for row in rows if row["kind"] == "file_import"} == {"begin", "unknown"}
    assert not owner.model_allowed


@pytest.mark.asyncio
async def test_initialization_receipts_gate_models_and_required_mcp(owner):
    owner.plan = replace(owner.plan, required_mcp=("files",))
    with pytest.raises(ControlDeniedError):
        owner.require_model()
    await prepare(owner)
    with pytest.raises(ControlDeniedError):
        owner.require_model()
    await owner.mark_mcp_ready("files")
    owner.require_model()
    assert any(record["seal_started"] for record in owner.test_records)
    assert owner.test_records[-1]["seal_receipt"]["event_id"]


@pytest.mark.asyncio
async def test_epoch_change_never_reauthorizes_a_pending_request(owner):
    await prepare(owner)
    old = owner.capture()
    revoked = []
    owner.add_revoker(lambda: revoked.append(owner.epoch))
    await owner.lock_network("idle")
    await owner.clear_lock("idle")
    assert owner.model_allowed
    assert len(revoked) == 2
    with pytest.raises(ControlDeniedError, match="authority changed"):
        owner.recheck(old)


@pytest.mark.asyncio
async def test_normal_close_has_one_bounded_lease_without_business_admission(owner):
    await prepare(owner)
    await owner.begin_close(preservation_timeout_seconds=0.15)
    expiry = owner.preservation_expires_at
    assert 0 < owner.remaining_lease_seconds() <= 0.15
    with pytest.raises(ControlDeniedError):
        owner.capture()
    await owner.begin_close(preservation_timeout_seconds=10)
    assert owner.preservation_expires_at == expiry
    async with asyncio.timeout(2):
        while owner.stop_result is None:
            await asyncio.sleep(0.01)
    assert owner.phase == Phase.CLOSED
    assert owner.remaining_lease_seconds() == 0
    assert "preservation_deadline" in owner.lock_reasons


@pytest.mark.asyncio
async def test_normal_close_preserves_absolute_deadline(owner):
    owner.plan = replace(
        owner.plan,
        config=replace(owner.plan.config, limits=SandboxLimits(workspace_ttl_seconds=0.2)),
    )
    owner.absolute_expires_at = owner._utc_clock() + 0.2
    owner._absolute_deadline = owner._clock() + 0.2
    await prepare(owner)
    absolute = owner.absolute_expires_at
    await owner.begin_close(preservation_timeout_seconds=10)
    assert owner.absolute_expires_at == absolute
    assert 0 < owner.remaining_lease_seconds() <= 0.2
    async with asyncio.timeout(2):
        while owner.stop_result is None:
            await asyncio.sleep(0.01)
    assert "absolute_deadline" in owner.lock_reasons


@pytest.mark.asyncio
async def test_lock_reasons_are_independent_and_failed_seal_cannot_unlock(owner):
    await prepare(owner)
    await owner.lock_network("idle")
    await owner.lock_network("credential_revoked")
    await owner.clear_lock("idle")
    assert owner.phase == Phase.LOCKED
    assert owner.lock_reasons == {"credential_revoked"}
    owner.seal_receipt = None
    with pytest.raises(ControlDeniedError, match="initialization"):
        await owner.clear_lock("credential_revoked")


@pytest.mark.asyncio
async def test_stop_during_cleanup_never_allows_seal_to_reopen(owner):
    await owner.begin_start()
    await owner.enter_setup()
    entered, release = asyncio.Event(), asyncio.Event()

    async def cleanup():
        entered.set()
        await release.wait()

    task = asyncio.create_task(owner.seal_setup(cleanup_processes=cleanup, apply_run_policy=done))
    await entered.wait()
    result = await owner.emergency_stop()
    assert result.status == "confirmed-deleted"
    assert not owner.model_allowed
    release.set()
    with pytest.raises(ControlDeniedError):
        await task
    assert owner.phase == Phase.CLOSED


@pytest.mark.asyncio
async def test_idle_is_suspended_by_activity_absolute_is_not(owner):
    ticks = [100.0]
    owner._clock = lambda: ticks[0]
    owner._utc_clock = lambda: 1000 + ticks[0]
    await prepare(owner)
    activity = await owner.begin_activity()
    owner._idle_deadline = 105
    ticks[0] = 110
    assert owner.deadline_reason() is None
    owner._absolute_deadline = 111
    ticks[0] = 112
    assert owner.deadline_reason() == "absolute_deadline"
    owner._absolute_deadline = None
    await owner.end_activity(activity)
    assert owner._idle_deadline == 112 + 3600
    assert owner.idle_expires_at == 1112 + 3600


@pytest.mark.asyncio
async def test_background_deadline_stops_without_another_tool_poll(owner):
    owner.plan = replace(
        owner.plan,
        config=replace(owner.plan.config, limits=SandboxLimits(command_timeout_seconds=0.03)),
    )
    await prepare(owner)
    await owner.begin_activity(command=True)
    async with asyncio.timeout(2):
        while owner.stop_result is None:
            await asyncio.sleep(0.01)
    assert owner.stop_result.status == "confirmed-deleted"
    assert "command_deadline" in owner.lock_reasons


@pytest.mark.asyncio
async def test_stale_active_state_and_snapshot_do_not_extend_deadlines(owner):
    saved = owner.serialize()
    saved["last_activity"] -= 3601
    saved["created_at"] -= 3601
    saved["idle_expires_at"] -= 3601
    saved["had_active_operations"] = True
    saved["seal_started"] = True
    owner.restore_deadlines(saved)
    assert owner.idle_expires_at == saved["idle_expires_at"]
    assert owner.lock_reasons == {
        "recovery_required",
        "unconfirmed_activity",
        "seal_unconfirmed",
        "deadline",
    }
    with pytest.raises(ControlDeniedError):
        await owner.begin_activity()


@pytest.mark.asyncio
async def test_failed_persistence_closes_admission(owner):
    await prepare(owner)

    async def fail(_data):
        raise OSError("synthetic disk failure")

    owner._persist = fail
    with pytest.raises(OSError):
        await owner.begin_activity()
    assert not owner.model_allowed
    assert owner.phase == Phase.LOCKED
    assert owner.lock_reasons == {"recovery_write_failed"}


@pytest.mark.asyncio
async def test_audit_failure_does_not_prevent_termination(owner):
    await prepare(owner)
    await owner.audit.aclose()
    assert (await owner.emergency_stop()).status == "confirmed-deleted"
    assert owner.phase == Phase.CLOSED


@pytest.mark.asyncio
async def test_setup_replacement_preserves_deadlines_authority_and_retires_old_owner(owner):
    await owner.begin_start()
    await owner.enter_setup()
    await owner.begin_seal()
    original = (
        owner.created_at,
        owner.last_activity,
        owner.idle_expires_at,
        owner.absolute_expires_at,
        owner._setup_deadline,
    )
    new = await owner.replacement_for_setup(
        replace(owner.identity, generation="replacement"),
        persist=owner._persist,
        terminate=owner._terminate,
        old_result=StopResult("confirmed-deleted", "old-vm-killed"),
    )
    try:
        assert owner.phase == Phase.CLOSED
        assert (await owner.emergency_stop()).reason == "old-vm-killed"
        assert new.plan is owner.plan
        await new.begin_start()
        assert (
            new.created_at,
            new.last_activity,
            new.idle_expires_at,
            new.absolute_expires_at,
            new._setup_deadline,
        ) == original
        await new.enter_setup()
        await new.seal_setup(cleanup_processes=done, apply_run_policy=done, recovering=True)
        assert new.model_allowed
        assert new.idle_expires_at == original[2]
    finally:
        await new.aclose()


@pytest.mark.asyncio
async def test_unconfirmed_old_compute_cannot_publish_replacement(owner):
    await owner.begin_start()
    await owner.enter_setup()
    await owner.begin_seal()
    with pytest.raises(ControlDeniedError, match="confirmed old compute"):
        await owner.replacement_for_setup(
            replace(owner.identity, generation="replacement"),
            persist=owner._persist,
            terminate=owner._terminate,
            old_result=StopResult("unconfirmed", "timeout"),
        )


@pytest.mark.asyncio
async def test_audit_queue_failure_synchronously_revokes_raw_business_emit(owner):
    await prepare(owner)
    owner.audit._queue._maxsize = 1
    revoked = []
    owner.add_revoker(lambda: revoked.append(True))
    event = AuditEvent(
        "request", owner.identity.owner_id, owner.identity.generation, "RUN", owner.epoch, "begin"
    )
    await owner.audit.emit(event, durable=False)
    with pytest.raises(AuditUnavailableError, match="queue is full"):
        await owner.audit.emit(event, durable=False)
    assert owner.phase == Phase.LOCKED
    assert owner.lock_reasons == {"audit_unavailable"}
    assert revoked == [True]
    with pytest.raises(ControlDeniedError):
        owner.capture()


@pytest.mark.asyncio
async def test_seal_does_not_admit_models_before_run_persistence(owner):
    await owner.begin_start()
    await owner.enter_setup()
    entered, release = asyncio.Event(), asyncio.Event()
    original = owner._persist

    async def persist(data):
        if data["phase"] == "RUN":
            entered.set()
            await release.wait()
        await original(data)

    owner._persist = persist
    seal = asyncio.create_task(owner.seal_setup(cleanup_processes=done, apply_run_policy=done))
    await entered.wait()
    assert not owner.model_allowed
    with pytest.raises(ControlDeniedError):
        owner.capture()
    await owner.emergency_stop()
    release.set()
    with pytest.raises(ControlDeniedError):
        await seal
    assert owner.phase == Phase.CLOSED and not owner.model_allowed


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["activity", "mcp"])
async def test_stop_during_persistence_cannot_admit_pending_operation(owner, operation):
    owner.plan = replace(owner.plan, required_mcp=("files",))
    await prepare(owner)
    entered, release = asyncio.Event(), asyncio.Event()
    original = owner._persist

    async def persist(data):
        if data["phase"] == "RUN":
            entered.set()
            await release.wait()
        await original(data)

    owner._persist = persist
    task = asyncio.create_task(
        owner.begin_activity() if operation == "activity" else owner.mark_mcp_ready("files")
    )
    await entered.wait()
    await owner.emergency_stop()
    release.set()
    with pytest.raises(ControlDeniedError):
        await task
    assert not owner._activities and not owner.ready_mcp
    assert owner.phase == Phase.CLOSED


@pytest.mark.asyncio
async def test_optional_idle_lock_closes_network_without_stopping_workspace(owner):
    owner.plan = replace(
        owner.plan,
        config=replace(
            owner.plan.config, limits=replace(owner.limits, idle_network_lock_seconds=0.03)
        ),
    )
    await prepare(owner)
    old_idle_expiry = owner.idle_expires_at
    async with asyncio.timeout(2):
        while owner.phase != Phase.LOCKED:
            await asyncio.sleep(0.005)
    assert owner.stop_result is None
    assert owner.lock_reasons == {"idle"}
    await owner.clear_lock("idle")
    owner.require_model()
    assert owner.idle_expires_at == old_idle_expiry


@pytest.mark.asyncio
async def test_active_call_suspends_network_idle_but_finishing_restarts_window(owner):
    ticks = [100.0]
    owner._clock = lambda: ticks[0]
    owner._utc_clock = lambda: 1000 + ticks[0]
    owner.plan = replace(
        owner.plan,
        config=replace(
            owner.plan.config, limits=replace(owner.limits, idle_network_lock_seconds=5)
        ),
    )
    await prepare(owner)
    activity = await owner.begin_activity(timeout=100)
    ticks[0] += 10
    assert not owner._idle_network_due()
    owner.capture()
    await owner.end_activity(activity)
    assert owner._idle_lock_deadline == 115
    ticks[0] = 116
    with pytest.raises(ControlDeniedError):
        owner.capture()
    assert owner.phase == Phase.LOCKED and "idle" in owner.lock_reasons


@pytest.mark.asyncio
async def test_finishing_after_stop_cannot_extend_persisted_idle_deadline(owner):
    await prepare(owner)
    activity = await owner.begin_activity()
    previous = owner.idle_expires_at
    await owner.emergency_stop()
    await owner.end_activity(activity)
    assert owner.idle_expires_at == previous


@pytest.mark.asyncio
async def test_sync_credential_revocation_invalidates_all_pending_admission(owner):
    await prepare(owner)
    before = owner.capture()
    owner.revoke_access("credential_revoked")
    assert owner.phase == Phase.LOCKED and owner.epoch > before.epoch
    with pytest.raises(ControlDeniedError):
        owner.recheck(before)
    await owner.emergency_stop()
    owner.revoke_access("another_reason")
    assert owner.phase == Phase.CLOSED


@pytest.mark.asyncio
async def test_initial_preparation_time_is_not_counted_as_input_idle(owner):
    ticks = [100.0]
    owner._clock = lambda: ticks[0]
    owner._utc_clock = lambda: 1000 + ticks[0]
    owner.plan = replace(
        owner.plan,
        config=replace(
            owner.plan.config, limits=replace(owner.limits, workspace_idle_timeout_seconds=5)
        ),
    )
    await owner.begin_start()
    await owner.enter_setup()
    ticks[0] += 10
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    owner.require_model()
    assert owner._idle_deadline == 115


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [True, float("nan"), float("inf"), 0, -1])
async def test_invalid_command_deadline_never_starts_activity(owner, timeout):
    await prepare(owner)
    with pytest.raises(ValueError):
        await owner.begin_activity(command=True, timeout=timeout)
    assert not owner._activities


@pytest.mark.asyncio
async def test_content_consumer_preparation_closes_model_gate_before_retiring_grants(owner):
    owner.plan = replace(owner.plan, required_mcp=("oauth",))
    await prepare(owner)
    await owner.mark_mcp_ready("oauth")
    previous = owner.capture()
    stages = []

    def capture_consumers():
        assert owner.phase == Phase.RUN
        assert not owner.model_allowed
        with pytest.raises(ControlDeniedError):
            owner.require_model()
        owner.ready_mcp.discard("oauth")
        owner.recheck(previous)  # Transport admission survives this preparation.
        stages.append("prepare")

    async def quiesce():
        assert owner.phase == Phase.SEALING
        with pytest.raises(ControlDeniedError):
            owner.recheck(previous)
        await asyncio.sleep(0)
        stages.append("quiesce")

    async def update(recheck):
        recheck()
        stages.append("update")
        return "updated"

    async def restart():
        assert not owner.model_allowed
        await owner.mark_mcp_ready("oauth")
        stages.append("restart")

    result = await owner.update_content(
        preflight=lambda: None,
        capture_consumers=capture_consumers,
        quiesce=quiesce,
        update=update,
        start_consumers=restart,
    )
    assert result == "updated" and stages == ["prepare", "quiesce", "update", "restart"]
    assert owner.epoch == previous.epoch + 1
    owner.require_model()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_failed_content_consumer_preparation_never_enters_mutation(owner, failure):
    owner.plan = replace(
        owner.plan,
        required_mcp=("oauth",),
        config=replace(
            owner.plan.config,
            limits=replace(owner.limits, inputs=replace(owner.limits.inputs, timeout_seconds=0.05)),
        ),
    )
    await prepare(owner)
    await owner.mark_mcp_ready("oauth")
    before = owner.capture()

    def capture_consumers():
        owner.ready_mcp.discard("oauth")
        raise failure()

    async def forbidden(*args):
        raise AssertionError("failed preparation reached content or consumer mutation")

    with pytest.raises(failure):
        await owner.update_content(
            preflight=lambda: None,
            capture_consumers=capture_consumers,
            quiesce=forbidden,
            update=forbidden,
            start_consumers=forbidden,
        )
    assert owner.capture() == before
    assert not owner._content_update_active and not owner.model_allowed
    await owner.mark_mcp_ready("oauth")  # Explicit binding can restore readiness.
    owner.require_model()


@pytest.mark.asyncio
async def test_content_consumer_wait_timeout_keeps_revoked_epoch_locked(owner):
    owner.plan = replace(
        owner.plan,
        config=replace(
            owner.plan.config,
            limits=replace(owner.limits, inputs=replace(owner.limits.inputs, timeout_seconds=0.05)),
        ),
    )
    await prepare(owner)
    before = owner.capture()

    async def wait_consumers():
        assert owner.phase == Phase.SEALING
        await asyncio.Event().wait()

    async def forbidden(*args):
        raise AssertionError("unconfirmed consumer shutdown reached mutation or restart")

    with pytest.raises(TimeoutError):
        await owner.update_content(
            preflight=lambda: None,
            capture_consumers=lambda: None,
            quiesce=wait_consumers,
            update=forbidden,
            start_consumers=forbidden,
        )
    assert owner.phase == Phase.LOCKED and owner.epoch > before.epoch
    assert not owner._content_update_active and owner._content_update_identity is None
    with pytest.raises(ControlDeniedError):
        owner.recheck(before)


@pytest.mark.asyncio
async def test_async_consumer_wait_cannot_keep_old_proxy_authority(owner, tmp_path):
    from koder_agent.auth.vault import SecretStore
    from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate
    from tests.auth.test_vault import FakeKeychain

    await prepare(owner)
    gate = EgressGate(SecretStore(tmp_path / "unused-vault", secure_storage=FakeKeychain()))
    try:
        access = await gate.prepare_phase_access(owner)
        header = access.proxy_authorization
        assert gate.authorize_proxy(header)[1] == owner.capture()

        async def wait_for_consumers():
            await asyncio.sleep(0)
            with pytest.raises(EgressDeniedError, match="invalid_proxy_credential"):
                gate.authorize_proxy(header)

        def capture():
            assert owner.capture() == access.admission
            assert not owner.model_allowed

        await owner.update_content(
            preflight=lambda: None,
            capture_consumers=capture,
            quiesce=wait_for_consumers,
            update=lambda _check: done(),
            start_consumers=done,
        )
    finally:
        await gate.aclose()
