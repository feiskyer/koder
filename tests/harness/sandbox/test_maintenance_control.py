from __future__ import annotations

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from koder_agent.harness.sandbox.audit import AuditUnavailableError, EventLog
from koder_agent.harness.sandbox.config import SandboxConfigV1
from koder_agent.harness.sandbox.control import (
    ControlDeniedError,
    ExecutionPlan,
    Phase,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)


@pytest_asyncio.fixture
async def controls(tmp_path):
    owners = []

    async def create(*, parent=None, prepare=True):
        records = []
        audit = EventLog(tmp_path / f"audit-{len(owners)}.sqlite")
        owner = WorkspaceControl(
            WorkspaceIdentity("runtime", "session", f"node-{len(owners)}", "generation"),
            ExecutionPlan("test", "policy", SandboxConfigV1(), "HostToolsOnly"),
            audit=audit,
            persist=AsyncMock(side_effect=lambda value: records.append(value)),
            terminate=AsyncMock(return_value=StopResult("confirmed-deleted", "test")),
            parent=parent,
            stop_timeout=0.1,
        )
        owner.test_records = records
        owners.append(owner)
        if prepare:
            await owner.begin_start()
            await owner.enter_setup()
            await owner.seal_setup(cleanup_processes=AsyncMock(), apply_run_policy=AsyncMock())
        return owner

    yield create
    for owner in reversed(owners):
        await owner.emergency_stop()
        if owner._timer is not None:
            await owner._timer
        await owner.audit.aclose()


def callbacks(**overrides):
    return {
        "operation_id": "approved-operation",
        "preflight": Mock(),
        "quiesce": AsyncMock(),
        "setup": AsyncMock(return_value=0),
        "cleanup_processes": AsyncMock(),
        "apply_run_policy": AsyncMock(),
        "start_consumers": AsyncMock(),
        **overrides,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("rebuild", [False, True])
async def test_transport_reload_requires_replacement_before_fetch_or_setup(controls, rebuild):
    original = await controls()
    requested = replace(original.plan, policy_digest="new-policy", network_path="ForcedProxy")
    current = original
    events = []

    async def replace_compute(adopt):
        nonlocal current
        assert current.maintenance.setup_outcome == "not_started"
        assert current.maintenance.cleanup_outcome == "confirmed"
        current = await original.replacement_for_setup(
            replace(original.identity, generation="new-transport"),
            persist=original._persist,
            terminate=original._terminate,
            old_result=StopResult("confirmed-deleted", "original-deleted"),
        )
        adopt(current)
        await current.begin_start()
        events.append("create")
        await current.enter_setup()

    async def fetch(recheck):
        recheck()
        assert current is not original and current.plan is requested
        events.append("fetch")

    async def setup(recheck):
        recheck()
        events.append("setup")
        return 0

    arguments = {
        **callbacks(setup=setup),
        "replacement_plan": requested,
        "apply_plan": AsyncMock(),
        "fetch_inputs": fetch,
        "rebuild_compute": replace_compute if rebuild else None,
    }
    try:
        if rebuild:
            result = await original.maintain(**arguments)
            assert result.stage == "complete" and current.model_allowed
            assert events == ["create", "fetch", "setup"]
        else:
            with pytest.raises(ControlDeniedError, match="replacement"):
                await original.maintain(**arguments)
            assert original.model_allowed and not events
    finally:
        if current is not original:
            await current.emergency_stop()
            await current.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_after_publication", [False, True])
async def test_maintenance_replacement_keeps_one_operation_and_fails_on_current_owner(
    controls, fail_after_publication
):
    original = await controls()
    original.plan = replace(
        original.plan,
        config=replace(
            original.plan.config,
            limits=replace(original.limits, workspace_ttl_seconds=60),
        ),
    )
    original._narrow_deadlines()
    expiry = original.absolute_expires_at
    old_admission = original.capture()
    current = original
    setup = AsyncMock(return_value=0)

    async def replace_compute(adopt):
        nonlocal current
        assert current.maintenance.setup_outcome == "success"
        assert current.maintenance.stage == "sealing"
        current = await original.replacement_for_setup(
            replace(original.identity, generation="fresh-domain"),
            persist=original._persist,
            terminate=original._terminate,
            old_result=StopResult("confirmed-deleted", "original-deleted"),
        )
        adopt(current)
        assert current._authority_lock.locked()
        assert current._maintenance_active and not current.model_allowed
        await current.begin_start()
        if fail_after_publication:
            raise RuntimeError("new domain failed to initialize")
        await current.enter_setup()

    cb = callbacks(setup=setup, replace_compute=replace_compute)
    try:
        if fail_after_publication:
            with pytest.raises(RuntimeError, match="new domain"):
                await original.maintain(**cb)
            assert current.phase == Phase.LOCKED
            assert current.maintenance.stage == "failed"
            assert current.maintenance.setup_outcome == "success"
            with pytest.raises(ControlDeniedError):
                await current.maintain(**callbacks(setup=setup))
        else:
            result = await original.maintain(**cb)
            assert result is current.maintenance
            assert current.model_allowed
            assert current.maintenance.operation_id == "approved-operation"
            assert current.setup_receipt.generation == current.identity.generation
            assert current.seal_receipt.generation == current.identity.generation
        setup.assert_awaited_once()
        assert original.phase == Phase.CLOSED
        assert current.absolute_expires_at == expiry
        assert not current._authority_lock.locked()
        assert not current._maintenance_active
        with pytest.raises(ControlDeniedError):
            original.recheck(old_admission)
    finally:
        await current.emergency_stop()
        await current.aclose()


@pytest.mark.asyncio
async def test_configuration_plan_changes_only_after_quiescence_and_reseals_new_digest(controls):
    owner = await controls()
    previous = owner.plan
    expiry, identity = owner.absolute_expires_at, owner.identity
    old_admission = owner.capture()
    requested = replace(previous, policy_digest="approved-new-policy")
    await owner.lock_network("policy_changed")
    observed = []

    async def stopped():
        observed.append("stop")
        assert owner.plan is previous

    async def apply(plan, recheck):
        recheck()
        observed.append("apply")
        assert plan is owner.plan and plan.policy_digest == "approved-new-policy"
        assert owner.maintenance.cleanup_outcome == "confirmed"
        assert owner.phase == Phase.SEALING and not owner.model_allowed

    async def setup(recheck):
        recheck()
        observed.append("setup")
        assert owner.plan.policy_digest == requested.policy_digest
        with pytest.raises(ControlDeniedError):
            owner.recheck(old_admission)
        return 0

    await owner.maintain(
        **callbacks(quiesce=stopped, setup=setup), replacement_plan=requested, apply_plan=apply
    )
    assert observed == ["stop", "apply", "setup"]
    assert (
        owner.model_allowed and owner.identity == identity and owner.absolute_expires_at == expiry
    )
    assert (
        owner.setup_receipt.policy_digest
        == owner.seal_receipt.policy_digest
        == requested.policy_digest
    )
    assert owner.maintenance.previous_policy_digest == previous.policy_digest
    assert owner.maintenance.requested_policy_digest == requested.policy_digest


@pytest.mark.asyncio
async def test_failed_configuration_apply_keeps_new_intent_locked_without_setup_replay(controls):
    owner = await controls()
    requested = replace(owner.plan, policy_digest="new-policy")
    setup = AsyncMock(return_value=0)
    with pytest.raises(RuntimeError, match="native policy unknown"):
        await owner.maintain(
            **callbacks(setup=setup),
            replacement_plan=requested,
            apply_plan=AsyncMock(side_effect=RuntimeError("native policy unknown")),
        )
    assert not owner.model_allowed and owner.phase == Phase.LOCKED
    assert owner.maintenance.requested_policy_digest == requested.policy_digest
    assert owner.maintenance.setup_outcome == "not_started"
    setup.assert_not_awaited()
    with pytest.raises(ControlDeniedError):
        owner.capture_configuration()


@pytest.mark.asyncio
async def test_maintenance_input_update_runs_only_after_confirmed_quiescence(controls):
    owner = await controls()
    epoch, order = owner.epoch, []

    async def quiesce():
        order.append("quiesce")
        assert owner.phase == Phase.SEALING
        assert owner.maintenance.cleanup_outcome == "unknown"

    async def inputs(recheck):
        recheck()
        order.append("inputs")
        assert owner.epoch == epoch + 1 and owner.phase == Phase.SEALING
        assert owner.maintenance.cleanup_outcome == "confirmed"
        assert not owner.model_allowed and not owner._activities
        assert owner.maintenance.setup_outcome == "not_started"

    async def setup(recheck):
        recheck()
        order.append("setup")
        assert owner.phase == Phase.SETUP
        return 0

    async def completed(recheck):
        recheck()
        order.append("outputs")
        assert owner.epoch == epoch + 2 and owner.phase == Phase.SEALING
        assert owner.maintenance.stage == "sealing"
        assert owner.maintenance.cleanup_outcome == "confirmed"
        assert owner.maintenance.setup_outcome == "success"
        assert not owner.model_allowed

    await owner.maintain(
        **callbacks(quiesce=quiesce, prepare_inputs=inputs, setup=setup, complete_setup=completed)
    )
    assert order == ["quiesce", "inputs", "setup", "outputs"]
    assert owner.model_allowed and owner.epoch == epoch + 2


@pytest.mark.asyncio
async def test_failed_input_update_does_not_run_or_replay_setup(controls):
    owner = await controls()

    async def inputs(recheck):
        recheck()
        raise RuntimeError("candidate write outcome unknown")

    setup = AsyncMock(return_value=0)
    with pytest.raises(RuntimeError, match="candidate write outcome unknown"):
        await owner.maintain(**callbacks(prepare_inputs=inputs, setup=setup))
    setup.assert_not_awaited()
    assert owner.phase == Phase.LOCKED and not owner.model_allowed
    assert owner.maintenance.setup_outcome == "not_started"
    assert owner.maintenance.cleanup_outcome == "confirmed"
    with pytest.raises(ControlDeniedError):
        await owner.maintain(**callbacks(operation_id="new-attempt", setup=setup))
    setup.assert_not_awaited()


@pytest.mark.asyncio
async def test_maintenance_revokes_twice_persists_intent_and_reseals(controls):
    owner = await controls()
    owner.plan = replace(owner.plan, required_mcp=("files",))
    await owner.mark_mcp_ready("files")
    identity, plan, deadline, old = (
        owner.identity,
        owner.plan,
        owner.absolute_expires_at,
        owner.capture(),
    )
    events, revoked, setup_grants = [], [], []
    owner.add_revoker(lambda: revoked.append(owner.epoch))

    def capture():
        events.append("capture")
        assert owner._authority_lock.locked() and owner._maintenance_active
        assert owner._maintenance_identity is not None
        assert not owner.model_allowed
        assert owner.capture() == old
        assert owner._receipts_valid()
        owner.ready_mcp.discard("files")

    async def quiesce():
        events.append("quiesce")
        assert owner.phase == Phase.SEALING
        assert not owner.model_allowed
        assert owner.test_records[-1]["maintenance"]["stage"] == "quiescing"
        with pytest.raises(ControlDeniedError):
            owner.capture(setup=True)
        with pytest.raises(ControlDeniedError):
            owner.recheck(old)

    async def setup(recheck):
        events.append("setup")
        assert owner.test_records[-1]["maintenance"]["setup_outcome"] == "unknown"
        recheck()
        setup_grants.append(owner.capture(setup=True))
        return 0

    async def cleanup():
        events.append("cleanup")
        assert owner.seal_started
        assert owner.test_records[-1]["maintenance"]["cleanup_outcome"] == "unknown"
        with pytest.raises(ControlDeniedError):
            owner.recheck(setup_grants[0])

    async def apply():
        events.append("policy")
        assert not owner.model_allowed

    async def start():
        events.append("start")
        assert owner.phase == Phase.RUN
        assert owner._receipts_valid()
        assert owner.test_records[-1]["seal_receipt"]["event_id"]
        assert not owner.model_allowed
        await owner.mark_mcp_ready("files")
        assert not owner.model_allowed

    result = await owner.maintain(
        **callbacks(
            capture_consumers=capture,
            quiesce=quiesce,
            setup=setup,
            cleanup_processes=cleanup,
            apply_run_policy=apply,
            start_consumers=start,
        )
    )
    assert events == ["capture", "quiesce", "setup", "cleanup", "policy", "start"]
    assert revoked == [old.epoch + 1, old.epoch + 2]
    assert owner.identity == identity and owner.plan is plan
    assert owner.absolute_expires_at == deadline
    assert result.stage == "complete" and result.setup_outcome == "success"
    assert owner.model_allowed
    assert owner._maintenance_identity is None
    rows = await owner.audit.recent(identity.owner_id, identity.generation)
    assert {row["operation_id"] for row in rows if row["kind"].startswith("maintenance_")} == {
        "approved-operation"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_capture_failure_revokes_before_cleanup_and_never_executes_setup(controls, failure):
    owner = await controls()
    old = owner.capture()

    def capture():
        assert owner.capture() == old and not owner.model_allowed
        raise failure()

    async def quiesce():
        assert owner.phase == Phase.LOCKED
        with pytest.raises(ControlDeniedError):
            owner.recheck(old)

    cb = callbacks(capture_consumers=capture, quiesce=quiesce)
    with pytest.raises(failure):
        await owner.maintain(**cb)
    cb["setup"].assert_not_awaited()
    cb["start_consumers"].assert_not_awaited()
    assert owner.maintenance.setup_outcome == "not_started"
    assert owner.maintenance.cleanup_outcome == "confirmed"
    assert not owner.model_allowed and owner._maintenance_identity is None


@pytest.mark.asyncio
async def test_maintenance_proxy_credentials_expire_before_each_async_cleanup(controls, tmp_path):
    from koder_agent.auth.vault import SecretStore
    from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate
    from tests.auth.test_vault import FakeKeychain

    owner = await controls()
    gate = EgressGate(SecretStore(tmp_path / "unused-vault", secure_storage=FakeKeychain()))
    setup_access = None
    try:
        old = await gate.prepare_phase_access(owner)

        def capture():
            assert gate.authorize_proxy(old.proxy_authorization)[1] == owner.capture()
            assert not owner.model_allowed

        async def quiesce():
            await asyncio.sleep(0)
            with pytest.raises(EgressDeniedError):
                gate.authorize_proxy(old.proxy_authorization)

        async def setup(recheck):
            nonlocal setup_access
            recheck()
            setup_access = await gate.prepare_phase_access(owner)
            assert gate.authorize_proxy(setup_access.proxy_authorization)[1].phase == Phase.SETUP
            return 0

        async def cleanup():
            await asyncio.sleep(0)
            with pytest.raises(EgressDeniedError):
                gate.authorize_proxy(setup_access.proxy_authorization)

        await owner.maintain(
            **callbacks(
                capture_consumers=capture,
                quiesce=quiesce,
                setup=setup,
                cleanup_processes=cleanup,
            )
        )
        current = await gate.prepare_phase_access(owner)
        assert gate.authorize_proxy(current.proxy_authorization)[1] == owner.capture()
        for expired in (old, setup_access):
            with pytest.raises(EgressDeniedError):
                gate.authorize_proxy(expired.proxy_authorization)
    finally:
        await gate.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", ["approval", "activity", "parent"])
async def test_preflight_rejection_does_not_revoke_or_call_consumers(controls, denial):
    parent = await controls() if denial == "parent" else None
    owner = await controls(parent=parent)
    cb = callbacks()
    if denial == "approval":
        cb["preflight"].side_effect = PermissionError("approval expired")
    elif denial == "activity":
        await owner.begin_activity()
    else:
        await parent.lock_network("policy_changed")
    before = owner.serialize()
    with pytest.raises(PermissionError):
        await owner.maintain(**cb)
    assert owner.serialize() == before
    for name in ("quiesce", "setup", "cleanup_processes", "apply_run_policy", "start_consumers"):
        cb[name].assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("confirm", [True, False])
async def test_command_watchers_must_remove_activity_before_setup(controls, confirm):
    owner = await controls()
    activity = await owner.begin_activity(command=True)

    async def quiesce():
        if confirm:
            await owner.end_activity(activity)

    cb = callbacks(quiesce=quiesce)
    if confirm:
        await owner.maintain(**cb)
        cb["setup"].assert_awaited_once()
    else:
        with pytest.raises(ControlDeniedError, match="not quiescent"):
            await owner.maintain(**cb)
        cb["setup"].assert_not_called()
        assert activity in owner._activities
        assert owner.maintenance.setup_outcome == "not_started"
        assert owner.maintenance.cleanup_outcome == "unknown"
        assert "maintenance_cleanup_unconfirmed" in owner.lock_reasons


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [9, RuntimeError("transport lost"), asyncio.CancelledError()])
async def test_setup_failure_keeps_lock_and_never_replays(controls, result):
    owner = await controls()
    cb = callbacks()
    if isinstance(result, BaseException):
        cb["setup"].side_effect = result
    else:
        cb["setup"].return_value = result
    with pytest.raises(BaseException) as caught:
        await owner.maintain(**cb)
    assert not isinstance(caught.value, AssertionError)
    assert owner.phase == Phase.LOCKED
    assert owner.maintenance.stage == "failed"
    assert owner.maintenance.setup_outcome == ("failed" if result == 9 else "unknown")
    assert owner.maintenance.cleanup_outcome == "confirmed"
    assert not owner.model_allowed
    cb["setup"].assert_awaited_once()
    cb["cleanup_processes"].assert_not_called()
    cb["start_consumers"].assert_not_called()
    assert cb["quiesce"].await_count == 2
    with pytest.raises(ControlDeniedError):
        await owner.clear_lock("maintenance_unconfirmed")
    with pytest.raises(ControlDeniedError):
        await owner.maintain(**cb)
    cb["setup"].assert_awaited_once()


@pytest.mark.asyncio
async def test_cancel_pending_setup_and_failed_cleanup_are_durable(controls):
    owner = await controls()
    entered = asyncio.Event()

    async def setup(recheck):
        entered.set()
        await asyncio.Event().wait()

    cb = callbacks(setup=setup, quiesce=AsyncMock(side_effect=[None, RuntimeError("still alive")]))
    task = asyncio.create_task(owner.maintain(**cb))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    saved = owner.test_records[-1]
    assert saved["maintenance"]["setup_outcome"] == "unknown"
    assert saved["maintenance"]["cleanup_outcome"] == "unknown"
    assert "maintenance_cleanup_unconfirmed" in saved["lock_reasons"]


@pytest.mark.asyncio
async def test_setup_timeout_does_not_extend_workspace_deadline(controls):
    owner = await controls()
    owner.plan = replace(
        owner.plan,
        config=replace(owner.plan.config, limits=replace(owner.limits, setup_timeout_seconds=0.03)),
    )
    absolute = owner.absolute_expires_at
    entered = asyncio.Event()

    async def setup(recheck):
        entered.set()
        await asyncio.Event().wait()

    with pytest.raises(TimeoutError):
        await owner.maintain(**callbacks(setup=setup))
    assert entered.is_set()
    assert owner.maintenance.setup_outcome == "unknown"
    assert owner.absolute_expires_at == absolute
    assert not owner.model_allowed


@pytest.mark.asyncio
async def test_ancestor_revocation_during_setup_cannot_be_overridden(controls):
    parent = await controls()
    owner = await controls(parent=parent)

    async def setup(recheck):
        await parent.lock_network("policy_changed")
        recheck()
        return 0

    cb = callbacks(setup=setup)
    with pytest.raises(ControlDeniedError):
        await owner.maintain(**cb)
    assert "ancestor_revoked" in owner.lock_reasons
    assert owner.maintenance.setup_outcome == "unknown"
    cb["cleanup_processes"].assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("callback", ["cleanup_processes", "apply_run_policy", "start_consumers"])
async def test_failure_after_setup_never_reopens_model_and_stops_consumers(controls, callback):
    owner = await controls()
    cb = callbacks(**{callback: AsyncMock(side_effect=RuntimeError("failed"))})
    with pytest.raises(RuntimeError):
        await owner.maintain(**cb)
    assert owner.maintenance.setup_outcome == "success"
    assert owner.maintenance.stage == "failed"
    assert owner.phase == Phase.LOCKED
    assert not owner.model_allowed
    assert cb["quiesce"].await_count == 2


@pytest.mark.asyncio
async def test_audit_failure_still_revokes_and_quiesces(controls, monkeypatch):
    owner = await controls()
    old = owner.capture()
    cb = callbacks()
    monkeypatch.setattr(owner.audit, "emit", AsyncMock(side_effect=AuditUnavailableError("full")))
    with pytest.raises(AuditUnavailableError):
        await owner.maintain(**cb)
    with pytest.raises(ControlDeniedError):
        owner.recheck(old)
    cb["quiesce"].assert_awaited_once()
    cb["setup"].assert_not_called()
    assert "audit_unavailable" in owner.lock_reasons
    assert owner.maintenance.setup_outcome == "not_started"


@pytest.mark.asyncio
@pytest.mark.parametrize("complete", [True, False])
async def test_recovery_preserves_progress_and_only_completed_maintenance_can_restore(
    controls, complete
):
    owner = await controls()
    cb = callbacks()
    if complete:
        await owner.maintain(**cb)
    else:
        cb["setup"].side_effect = RuntimeError("unknown")
        with pytest.raises(RuntimeError):
            await owner.maintain(**cb)
    saved = owner.serialize()
    recovered = await controls(prepare=False)
    recovered.identity = replace(recovered.identity, node_id=owner.identity.node_id)
    if complete:
        await recovered.begin_start(recovery=saved)
        assert recovered.phase == Phase.STARTING
    else:
        with pytest.raises(ControlDeniedError, match="recovery lacks"):
            await recovered.begin_start(recovery=saved)
        assert recovered.phase == Phase.LOCKED
        assert "maintenance_unconfirmed" in recovered.lock_reasons
    assert recovered.maintenance == owner.maintenance
    assert not recovered.model_allowed


@pytest.mark.asyncio
async def test_old_records_without_maintenance_keep_the_existing_recovery_path(controls):
    owner = await controls()
    saved = owner.serialize()
    del saved["maintenance"]
    recovered = await controls(prepare=False)
    recovered.identity = replace(recovered.identity, node_id=owner.identity.node_id)
    await recovered.begin_start(recovery=saved)
    assert recovered.phase == Phase.STARTING
    assert recovered.maintenance is None


@pytest.mark.asyncio
async def test_completion_is_not_visible_until_its_record_is_saved(controls):
    owner = await controls()
    persist = owner._persist

    async def save(data):
        if data["maintenance"] and data["maintenance"]["stage"] == "complete":
            assert not owner.model_allowed
        await persist(data)

    owner._persist = save
    await owner.maintain(**callbacks())
    assert owner.model_allowed


@pytest.mark.asyncio
async def test_new_maintenance_has_finite_setup_budget_without_renewing_absolute_expiry(controls):
    owner = await controls()
    owner.plan = replace(
        owner.plan,
        config=replace(owner.plan.config, limits=replace(owner.limits, workspace_ttl_seconds=60)),
    )
    owner._narrow_deadlines()
    old_expiry = owner.absolute_expires_at
    starts = []

    async def setup(recheck):
        starts.append(owner.maintenance.started_at)
        assert owner.remaining_lease_seconds() <= owner.limits.setup_timeout_seconds
        assert owner.maintenance.setup_expires_at <= owner.absolute_expires_at
        return 0

    await owner.maintain(**callbacks(operation_id="one", setup=setup))
    old = owner.capture()
    await owner.maintain(**callbacks(operation_id="two", setup=setup))
    assert starts[1] >= starts[0]
    assert owner.epoch == old.epoch + 2
    assert owner.absolute_expires_at == old_expiry
    repeated = callbacks(operation_id="two")
    before = owner.serialize()
    with pytest.raises(ControlDeniedError, match="already started"):
        await owner.maintain(**repeated)
    assert owner.serialize() == before
    repeated["quiesce"].assert_not_called()
    repeated["setup"].assert_not_called()


@pytest.mark.asyncio
async def test_failure_to_persist_setup_intent_never_executes_setup(controls):
    owner = await controls()
    persist = owner._persist

    async def save(data):
        if data["maintenance"]["stage"] == "setup":
            raise OSError("disk unavailable")
        await persist(data)

    owner._persist = save
    cb = callbacks()
    with pytest.raises(OSError):
        await owner.maintain(**cb)
    cb["setup"].assert_not_called()
    assert not owner.model_allowed
    assert "recovery_write_failed" in owner.lock_reasons
    assert owner.maintenance.setup_outcome == "not_started"
    assert owner.maintenance.cleanup_outcome == "confirmed"


@pytest.mark.asyncio
async def test_known_setup_exit_is_retained_when_authority_changes_at_return(controls):
    owner = await controls()

    async def setup(recheck):
        owner.revoke_access("credential_revoked")
        return 7

    with pytest.raises(ControlDeniedError):
        await owner.maintain(**callbacks(setup=setup))
    assert owner.maintenance.setup_outcome == "failed"
    assert owner.maintenance.exit_code == 7
    assert owner.maintenance.reason == "setup_failed"
    assert "credential_revoked" in owner.lock_reasons


@pytest.mark.asyncio
async def test_missing_required_consumer_cannot_finish_maintenance(controls):
    owner = await controls()
    owner.plan = replace(owner.plan, required_mcp=("files",))
    await owner.mark_mcp_ready("files")
    cb = callbacks()
    with pytest.raises(ControlDeniedError, match="not ready"):
        await owner.maintain(**cb)
    assert not owner.model_allowed
    assert owner.maintenance.stage == "failed"
    assert cb["quiesce"].await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [("stage", "invented"), ("setup_expires_at", "forever"), ("setup_outcome", "unknown")],
)
async def test_malformed_or_unconfirmed_completed_maintenance_never_recovers(
    controls, field, value
):
    owner = await controls()
    await owner.maintain(**callbacks())
    saved = owner.serialize()
    saved["maintenance"][field] = value
    recovered = await controls(prepare=False)
    recovered.identity = replace(recovered.identity, node_id=owner.identity.node_id)
    with pytest.raises(ControlDeniedError):
        await recovered.begin_start(recovery=saved)
    assert recovered.phase == Phase.LOCKED
    assert "invalid_maintenance" in recovered.lock_reasons
