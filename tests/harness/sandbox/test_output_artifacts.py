"""Output versions survive compute deletion without implying host project export."""

from __future__ import annotations

import asyncio
import io
import json
import time
import uuid
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from koder_agent.harness.sandbox import output_artifacts
from koder_agent.harness.sandbox.artifacts import ArtifactLimits
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.config import InputLimits, SandboxConfigV1
from koder_agent.harness.sandbox.content import ContentLedger
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.output_artifacts import OutputArtifactError, OutputArtifacts
from tests.harness.sandbox.test_sdk_binding import binding as binding

PRODUCER = {"kind": "command", "name": "fixture", "operation_id": "synthetic-command"}


@pytest_asyncio.fixture
async def outputs(binding, tmp_path):
    await binding.runtime.prepare()
    audit = EventLog(tmp_path / "output-audit.sqlite")

    async def done(*args):
        pass

    async def terminate():
        return StopResult("confirmed-deleted", "fixture_finished")

    owner = WorkspaceControl(
        WorkspaceIdentity(
            "runtime", binding.history.session_id, binding.runtime.node_id, "generation"
        ),
        ExecutionPlan("test", "policy", SandboxConfigV1(), "HostToolsOnly"),
        audit=audit,
        persist=done,
        terminate=terminate,
    )
    await owner.begin_start()
    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    approvals = []

    async def authorize(operation, details):
        approvals.append((operation, details))
        return True

    store = OutputArtifacts(
        files=binding.runtime.files,
        owner=owner,
        data_root=tmp_path / "output-store",
        authorize=authorize,
    )
    try:
        yield SimpleNamespace(store=store, binding=binding, owner=owner, approvals=approvals)
    finally:
        await owner.emergency_stop()
        await owner.aclose()
        await audit.aclose()


@pytest.mark.asyncio
async def test_exact_versions_and_independent_save_survive_compute_deletion(outputs):
    store = outputs.store
    session = await outputs.binding.runtime.workspace.start()
    first = await store.capture("sample.txt", producer=PRODUCER)
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"changed\x00\xff"))
    second = await store.capture("sample.txt", producer={**PRODUCER, "operation_id": "another"})
    assert first["id"] != second["id"] and first["sha256"] != second["sha256"]
    assert len(await store.list()) == 2
    assert first["save_status"] == second["save_status"] == "unsaved"
    with pytest.raises(OutputArtifactError, match="no confirmed independent save"):
        await store.read_saved(first["id"])
    saved_first = await store.save(first["id"])
    await store.save(second["id"])
    assert saved_first["save_status"] == "saved"
    assert saved_first["saved_location"] == f"saved/{first['id']}"
    assert not store._candidate(first).exists()
    assert store._saved(first).stat().st_mode & 0o777 == 0o600
    assert outputs.binding.runtime.files.content.artifacts == []
    assert outputs.binding.runtime.files.content.exports == []
    assert (outputs.binding.origin / "sample.txt").read_bytes() == b"before\n"
    await outputs.binding.runtime.aclose()
    await outputs.owner.emergency_stop()
    assert await store.read_saved(first["id"]) == b"before\n"
    assert await store.read_saved(second["id"]) == b"changed\x00\xff"
    persisted = json.loads((outputs.binding.runtime.data_root / "state.json").read_text())
    assert all(item["save_status"] == "saved" for item in persisted["content"]["outputs"])
    assert [operation for operation, _ in outputs.approvals].count("save") == 2


@pytest.mark.asyncio
async def test_artifact_source_read_and_independent_save_each_need_authorization(outputs):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    calls = []

    async def deny(operation, details):
        calls.append(operation)
        return False

    outputs.store.authorize = deny
    with pytest.raises(PermissionError, match="save was not authorized"):
        await outputs.store.save(record["id"])
    assert not outputs.store._saved(record).exists()
    assert outputs.store.reference(record["id"])["save_status"] == "unsaved"
    assert calls == ["save"]


@pytest.mark.asyncio
@pytest.mark.parametrize("identity_field", ["runtime_id", "session_id", "node_id", "generation"])
async def test_copied_reference_does_not_grant_another_identity_access(outputs, identity_field):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await outputs.store.save(record["id"])
    original = outputs.owner.identity
    outputs.owner.identity = replace(original, **{identity_field: "another"})
    try:
        with pytest.raises(PermissionError):
            await outputs.store.read_saved(record["id"])
        assert await outputs.store.list() == []
    finally:
        outputs.owner.identity = original


@pytest.mark.asyncio
async def test_expiry_does_not_extend_after_save_or_compute_shutdown(outputs):
    outputs.store.limits = ArtifactLimits(ttl_seconds=1)
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    saved = await outputs.store.save(record["id"])
    assert saved["expires_at"] == record["expires_at"]
    live = outputs.store.files.content.outputs[0]
    live["expires_at"] = time.time() - 1
    with pytest.raises(PermissionError, match="expired"):
        await outputs.store.read_saved(record["id"])
    assert await outputs.store.list() == []


@pytest.mark.asyncio
async def test_locked_during_capture_does_not_publish_version(outputs):
    async def revoke(operation, details):
        await outputs.owner.lock_network("fixture")
        return True

    outputs.store.authorize = revoke
    with pytest.raises(PermissionError):
        await outputs.store.capture("sample.txt", producer=PRODUCER)
    assert outputs.store.files.content.outputs == []
    assert not outputs.store.data_root.exists()


@pytest.mark.asyncio
async def test_live_saved_read_rechecks_admission_after_authorization(outputs):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await outputs.store.save(record["id"])

    async def revoke(operation, details):
        await outputs.owner.lock_network("fixture")
        return True

    outputs.store.authorize = revoke
    with pytest.raises(PermissionError):
        await outputs.store.read_saved(record["id"])


@pytest.mark.asyncio
@pytest.mark.parametrize("saved", [False, True])
async def test_captured_read_uses_frozen_bytes_without_saving_or_recapturing(outputs, saved):
    store = outputs.store
    record = await store.capture("sample.txt", producer=PRODUCER)
    if saved:
        record = await store.save(record["id"])
    session = await outputs.binding.runtime.workspace.start()
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"later workspace change"))
    approvals = deepcopy(outputs.approvals)
    metadata, data = await store.read_captured(record["id"])
    assert data == b"before\n" and metadata == record
    assert outputs.approvals == approvals
    assert store.files.content.outputs == [record]
    metadata["producer"]["name"] = "caller mutation"
    assert store.reference(record["id"])["producer"] == PRODUCER


@pytest.mark.asyncio
async def test_captured_read_waits_for_an_inflight_atomic_save(outputs, monkeypatch):
    import threading

    store = outputs.store
    record = await store.capture("sample.txt", producer=PRODUCER)
    moved, release = threading.Event(), threading.Event()
    save_file = output_artifacts._save_file

    def pause_after_move(*args):
        save_file(*args)
        moved.set()
        assert release.wait(5)

    monkeypatch.setattr(output_artifacts, "_save_file", pause_after_move)
    saving = asyncio.create_task(store.save(record["id"]))
    reading = None
    try:
        assert await asyncio.to_thread(moved.wait, 5)
        assert not store._candidate(record).exists()
        reading = asyncio.create_task(store.read_captured(record["id"]))
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(reading), 0.05)
        release.set()
        saved = await saving
        metadata, data = await reading
        assert metadata == saved and data == b"before\n"
    finally:
        release.set()
        await asyncio.gather(
            saving, *([reading] if reading is not None else []), return_exceptions=True
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["deny", "lock", "owner"])
async def test_captured_read_rechecks_current_file_and_owner_authority(
    outputs, monkeypatch, change
):
    store = outputs.store
    record = await store.capture("sample.txt", producer=PRODUCER)
    owner = store.owner

    async def authorize(tool, args):
        assert tool == "read_file" and args == {"path": record["path"]}
        if change == "deny":
            raise PermissionError("current source read denied")
        if change == "lock":
            await owner.lock_network("test read revoked")
        else:
            store.owner = SimpleNamespace(identity=owner.identity)

    def must_not_read(*args):
        raise AssertionError("private bytes were read after authority changed")

    monkeypatch.setattr(store.files, "authorize", authorize)
    monkeypatch.setattr(output_artifacts, "_candidate_bytes", must_not_read)
    try:
        with pytest.raises(PermissionError):
            await store.read_captured(record["id"])
    finally:
        store.owner = owner


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["expired", "corrupt", "historical", "closed"])
async def test_captured_read_rejects_unavailable_versions_without_recreating_them(outputs, state):
    store = outputs.store
    record = await store.capture("sample.txt", producer=PRODUCER)
    identity = store.owner.identity
    if state == "expired":
        store.files.content.outputs[0]["expires_at"] = time.time() - 1
    elif state == "corrupt":
        store._candidate(record).write_bytes(b"corrupt")
    elif state == "historical":
        store._source_identity = identity
        store.owner.identity = replace(identity, generation="later")
    else:
        await store.owner.emergency_stop()
    try:
        error = ValueError if state == "corrupt" else PermissionError
        with pytest.raises(error):
            await store.read_captured(record["id"])
        assert len(store.files.content.outputs) == 1
        assert not store._saved(record).exists()
    finally:
        store.owner.identity = identity


@pytest.mark.asyncio
async def test_save_write_then_failure_reconciles_existing_bytes_without_replay(
    outputs, monkeypatch
):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    save = output_artifacts._save_file
    writes = []

    def fail_after_write(*args):
        writes.append(1)
        save(*args)
        raise OSError("synthetic final fsync failure")

    monkeypatch.setattr(output_artifacts, "_save_file", fail_after_write)
    with pytest.raises(OutputArtifactError, match="unconfirmed"):
        await outputs.store.save(record["id"])
    assert outputs.store.reference(record["id"])["save_status"] == "unknown"
    reconciled = await outputs.store.reconcile(record["id"])
    assert reconciled["save_status"] == "saved"
    assert writes == [1]
    assert await outputs.store.read_saved(record["id"]) == b"before\n"


@pytest.mark.asyncio
async def test_save_before_write_failure_never_claims_independent_save(outputs, monkeypatch):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)

    def fail(*args):
        raise OSError("before writing")

    monkeypatch.setattr(output_artifacts, "_save_file", fail)
    with pytest.raises(OutputArtifactError, match="unconfirmed"):
        await outputs.store.save(record["id"])
    reconciled = await outputs.store.reconcile(record["id"])
    assert reconciled["status"] == "complete" and reconciled["save_status"] == "missing"
    assert not outputs.store._saved(record).exists()
    with pytest.raises(OutputArtifactError, match="no confirmed"):
        await outputs.store.read_saved(record["id"])


@pytest.mark.asyncio
async def test_capture_receipt_failure_reconciles_frozen_bytes_not_current_source(outputs):
    original = outputs.store.persist
    failed = False

    async def fail_once():
        nonlocal failed
        if not failed and outputs.store.files.content.outputs[-1]["status"] == "complete":
            failed = True
            raise OSError("synthetic receipt failure")
        await original()

    outputs.store.persist = fail_once
    with pytest.raises(OutputArtifactError, match="capture outcome is unconfirmed"):
        await outputs.store.capture("sample.txt", producer=PRODUCER)
    record = outputs.store.files.content.outputs[0]
    assert "artifact_persistence_failed" in outputs.owner.lock_reasons
    session = await outputs.binding.runtime.workspace.start()
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"new producer version"))
    assert record["status"] == "unknown"
    result = await outputs.store.reconcile(record["id"])
    assert result["status"] == "complete"
    assert outputs.store._candidate(record).read_bytes() == b"before\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["delete", "replace", "symlink"])
async def test_missing_or_corrupt_saved_bytes_do_not_regenerate_from_workspace(outputs, damage):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await outputs.store.save(record["id"])
    path = outputs.store._saved(record)
    path.unlink()
    if damage == "replace":
        path.write_bytes(b"changed")
    elif damage == "symlink":
        path.symlink_to(outputs.binding.origin / "sample.txt")
    reconciled = await outputs.store.reconcile(record["id"])
    assert reconciled["save_status"] == ("missing" if damage == "delete" else "corrupt")
    assert reconciled["status"] == "missing"
    with pytest.raises(OutputArtifactError):
        await outputs.store.read_saved(record["id"])


@pytest.mark.asyncio
async def test_cancel_after_owned_write_settles_then_reconciles(outputs, monkeypatch):
    import threading

    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    writing, release = threading.Event(), threading.Event()
    save = output_artifacts._save_file

    def delayed(*args):
        save(*args)
        writing.set()
        assert release.wait(3)

    monkeypatch.setattr(output_artifacts, "_save_file", delayed)
    task = asyncio.create_task(outputs.store.save(record["id"]))
    while not writing.is_set():
        await asyncio.sleep(0.01)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert outputs.store.reference(record["id"])["save_status"] == "unknown"
    assert (await outputs.store.reconcile(record["id"]))["save_status"] == "saved"


@pytest.mark.asyncio
async def test_ledger_restore_preserves_old_mcp_table_and_rejects_forged_save_path(outputs):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await outputs.store.save(record["id"])
    content = outputs.store.files.content
    state = content.state()
    restored = ContentLedger(content.prepared, owner=content.owner, state=state)
    assert restored.outputs == content.outputs and restored.artifacts == content.artifacts
    state["outputs"][0]["saved_location"] = "/tmp/elsewhere"
    with pytest.raises(ValueError, match="output artifact"):
        ContentLedger(content.prepared, owner=content.owner, state=state)
    legacy = deepcopy(content.state())
    legacy.pop("outputs")
    assert ContentLedger(content.prepared, owner=content.owner, state=legacy).outputs == []


@pytest.mark.asyncio
async def test_output_limit_rejects_before_creating_candidate(outputs):
    outputs.store.limits = ArtifactLimits(max_file_bytes=2, max_batch_bytes=2)
    with pytest.raises(OutputArtifactError, match="single-file byte limit"):
        await outputs.store.capture("sample.txt", producer=PRODUCER)
    assert not outputs.store.data_root.exists()
    assert outputs.store.files.content.outputs == []


@pytest.mark.asyncio
async def test_output_catalog_quota_bounds_retained_versions(outputs, monkeypatch):
    monkeypatch.setattr(output_artifacts, "MAX_ARTIFACTS", 1)
    first = await outputs.store.capture("sample.txt", producer=PRODUCER)
    with pytest.raises(ValueError, match="output artifact ledger"):
        await outputs.store.capture("sample.txt", producer=PRODUCER)
    assert len(outputs.store.files.content.outputs) == 1
    assert list((outputs.store.data_root / "candidates").iterdir()) == [
        outputs.store._candidate(first)
    ]


@pytest.mark.asyncio
async def test_explicit_run_as_is_not_silently_read_as_control_identity(outputs):
    outputs.store.files.user = "workload-user"
    with pytest.raises(OutputArtifactError, match="explicit runAs"):
        await outputs.store.capture("sample.txt", producer=PRODUCER)
    assert not outputs.store.data_root.exists()


@pytest_asyncio.fixture
async def receiving(outputs, tmp_path):
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox

    origin = tmp_path / "receiver-project"
    origin.mkdir()
    (origin / "keep.txt").write_text("receiver original")
    history = EnhancedSQLiteSession("receiver", db_path=tmp_path / "receiver.sqlite")
    runtime = await ManagedSandbox.from_settings(
        origin=origin,
        history=history,
        data_root=tmp_path / "receiver-state",
        allowed_tools=[SimpleNamespace(name=name) for name in outputs.binding.runtime.allowed],
        overrides={"enabled": True, "backend": "unix-local", "networkAccess": True},
    )
    await runtime.prepare()

    async def done(*args):
        pass

    async def terminate():
        return StopResult("confirmed-deleted", "receiver_finished")

    owner = WorkspaceControl(
        WorkspaceIdentity("receiver-runtime", "receiver", "main", "receiver-generation"),
        ExecutionPlan("test", "receiver-policy", SandboxConfigV1(), "HostToolsOnly"),
        audit=outputs.owner.audit,
        persist=done,
        terminate=terminate,
    )
    await owner.begin_start()
    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    calls = []

    async def authorize(operation, details):
        calls.append((operation, details))
        return True

    store = OutputArtifacts(
        files=runtime.files,
        owner=owner,
        data_root=tmp_path / "receiver-artifacts",
        authorize=authorize,
    )
    try:
        yield SimpleNamespace(store=store, runtime=runtime, owner=owner, approvals=calls)
    finally:
        await runtime.aclose()
        await owner.emergency_stop()
        await owner.aclose()
        history.close()


async def saved_output(outputs):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await outputs.store.save(record["id"])
    return record


RECEIVER = {"tool": "read_file", "parameter": "path", "purpose": "inspect generated output"}


@pytest.mark.asyncio
async def test_saved_output_enters_another_generation_once_after_source_compute_close(
    outputs, receiving
):
    record = await saved_output(outputs)
    await outputs.binding.runtime.aclose()
    await outputs.owner.emergency_stop()
    budget = receiving.runtime.prepared.input_budget
    before = budget.summary()
    identifier = uuid.uuid4().hex
    receipt = await outputs.store.transfer_to(
        record["id"], receiving.store, receiver=RECEIVER, transfer_id=identifier
    )
    assert receipt["status"] == "complete"
    assert receipt["source"]["identity"] == record["identity"]
    assert receipt["identity"]["generation"] == "receiver-generation"
    session = await receiving.runtime.workspace.start()
    assert await session.read_bounded(Path(receipt["path"]), max_bytes=20) == b"before\n"
    assert (receiving.runtime.origin / "keep.txt").read_text() == "receiver original"
    assert budget.bytes == before["bytes"] + len(b"before\n")
    assert budget.staging_bytes == before["staging_bytes"] + len(b"before\n")
    assert budget.files == before["files"] + 1
    assert budget.entries == before["entries"] + 2
    charged = budget.summary()
    assert (
        await outputs.store.transfer_to(
            record["id"], receiving.store, receiver=RECEIVER, transfer_id=identifier
        )
        == receipt
    )
    assert budget.summary() == charged
    assert receiving.runtime.files.content.artifacts == []
    content = receiving.runtime.files.content
    assert ContentLedger(
        content.prepared, owner=content.owner, state=content.state()
    ).output_imports == [receipt]
    assert [operation for operation, _ in receiving.approvals] == ["receive", "receive"]


@pytest.mark.asyncio
async def test_output_receiver_consent_is_separate_from_source_read_permission(outputs, receiving):
    record = await saved_output(outputs)
    before = receiving.runtime.prepared.input_budget.summary()

    async def deny(operation, details):
        assert operation == "receive" and details["receiver"] == RECEIVER
        return False

    receiving.store.authorize = deny
    with pytest.raises(PermissionError, match="receive was not authorized"):
        await outputs.store.transfer_to(record["id"], receiving.store, receiver=RECEIVER)
    assert receiving.runtime.files.content.output_imports == []
    assert receiving.runtime.prepared.input_budget.summary() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("dimension", ["max_bytes", "staging_bytes", "max_entries"])
async def test_output_input_uses_the_existing_shared_budget(outputs, receiving, dimension):
    record = await saved_output(outputs)
    budget = receiving.runtime.prepared.input_budget
    value = (
        budget.entries + 1
        if dimension == "max_entries"
        else (budget.staging_bytes if dimension == "staging_bytes" else budget.bytes)
        + record["size"]
        - 1
    )
    budget.limits = InputLimits(**{dimension: value})
    before = budget.summary()
    with pytest.raises(OutputArtifactError, match="did not complete"):
        await outputs.store.transfer_to(record["id"], receiving.store, receiver=RECEIVER)
    assert budget.summary() == before
    assert receiving.runtime.files.content.output_imports == []


@pytest.mark.asyncio
async def test_output_transfer_cannot_bypass_receiver_tool_denial(outputs, receiving):
    record = await saved_output(outputs)
    receiving.runtime.allowed = frozenset(receiving.runtime.allowed - {"write_file"})
    with pytest.raises(PermissionError, match="not enabled"):
        await outputs.store.transfer_to(record["id"], receiving.store, receiver=RECEIVER)
    assert receiving.runtime.files.content.output_imports == []


@pytest.mark.asyncio
async def test_transfer_id_cannot_be_rebound_to_another_use(outputs, receiving):
    record = await saved_output(outputs)
    identifier = uuid.uuid4().hex
    await outputs.store.transfer_to(
        record["id"], receiving.store, receiver=RECEIVER, transfer_id=identifier
    )
    before = receiving.runtime.prepared.input_budget.summary()
    with pytest.raises(PermissionError, match="another source or receiver"):
        await outputs.store.transfer_to(
            record["id"],
            receiving.store,
            receiver={**RECEIVER, "tool": "run_shell"},
            transfer_id=identifier,
        )
    assert receiving.runtime.prepared.input_budget.summary() == before


@pytest.mark.asyncio
async def test_changed_received_copy_is_not_silently_overwritten_on_retry(outputs, receiving):
    record = await saved_output(outputs)
    identifier = uuid.uuid4().hex
    receipt = await outputs.store.transfer_to(
        record["id"], receiving.store, receiver=RECEIVER, transfer_id=identifier
    )
    session = await receiving.runtime.workspace.start()
    await session.write(Path(receipt["path"]), io.BytesIO(b"receiver changes"))
    with pytest.raises(OutputArtifactError, match="no longer matches"):
        await outputs.store.transfer_to(
            record["id"], receiving.store, receiver=RECEIVER, transfer_id=identifier
        )
    assert await session.read_bounded(Path(receipt["path"]), max_bytes=30) == b"receiver changes"


@pytest.mark.asyncio
async def test_failed_input_copy_cleans_owned_staging_and_rolls_back_reservation(
    outputs, receiving, monkeypatch
):
    record = await saved_output(outputs)
    session = await receiving.runtime.workspace.start()
    write = session.write

    async def fail_after_write(*args, **kwargs):
        await write(*args, **kwargs)
        raise RuntimeError("acknowledged synthetic copy failure")

    monkeypatch.setattr(session, "write", fail_after_write)
    budget = receiving.runtime.prepared.input_budget
    before = budget.summary()
    identifier = uuid.uuid4().hex
    with pytest.raises(OutputArtifactError, match="did not complete"):
        await outputs.store.transfer_to(
            record["id"], receiving.store, receiver=RECEIVER, transfer_id=identifier
        )
    assert budget.summary() == before
    assert receiving.runtime.files.content.output_imports[0]["status"] == "failed"
    listing = await session.ls("inputs/artifacts")
    assert not listing


@pytest.mark.asyncio
async def test_unknown_input_publication_locks_budget_and_never_replays(
    outputs, receiving, monkeypatch
):
    record = await saved_output(outputs)
    calls = []

    async def unknown(target, receipt, data, admission, recheck):
        calls.append(receipt["id"])
        session = await target.files.workspace.start()
        await session.mkdir(Path(receipt["path"]).parent, parents=True)
        await session.write(Path(receipt["path"]), io.BytesIO(data))
        raise output_artifacts._InputCopyError(uncertain=True)

    monkeypatch.setattr(output_artifacts, "_publish_input", unknown)
    identifier = uuid.uuid4().hex
    with pytest.raises(OutputArtifactError, match="did not complete"):
        await outputs.store.transfer_to(
            record["id"], receiving.store, receiver=RECEIVER, transfer_id=identifier
        )
    assert not receiving.runtime.prepared.input_budget.known
    assert receiving.runtime.files.content.output_imports[0]["status"] == "unknown"
    assert "artifact_input_unconfirmed" in receiving.owner.lock_reasons
    with pytest.raises(PermissionError):
        await outputs.store.transfer_to(
            record["id"], receiving.store, receiver=RECEIVER, transfer_id=identifier
        )
    assert calls == [identifier]


@pytest.mark.asyncio
@pytest.mark.parametrize("first_save_fails", [False, True])
async def test_history_view_reloads_saved_version_under_new_generation_authority(
    outputs, receiving, monkeypatch, first_save_fails
):
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox

    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    if first_save_fails:

        def fail_before_write(*args):
            raise OSError("synthetic interrupted save")

        with monkeypatch.context() as patch:
            patch.setattr(output_artifacts, "_save_file", fail_before_write)
            with pytest.raises(OutputArtifactError):
                await outputs.store.save(record["id"])
    else:
        await outputs.store.save(record["id"])
    old_identity = outputs.owner.identity
    old_runtime = outputs.binding.runtime
    await old_runtime.aclose()
    await outputs.owner.emergency_stop()
    restored = await ManagedSandbox.from_settings(
        origin=old_runtime.origin,
        history=outputs.binding.history,
        data_root=old_runtime.data_root,
        allowed_tools=[SimpleNamespace(name=name) for name in old_runtime.allowed],
    )
    await restored.prepare()

    async def done(*args):
        pass

    async def terminate():
        return StopResult("confirmed-deleted", "history_consumer_closed")

    current = WorkspaceControl(
        replace(old_identity, generation="new-generation"),
        outputs.owner.plan,
        audit=outputs.owner.audit,
        persist=done,
        terminate=terminate,
    )
    await current.begin_start()
    await current.enter_setup()
    await current.seal_setup(cleanup_processes=done, apply_run_policy=done)
    requests = []

    async def approve(operation, details):
        requests.append((operation, details))
        return True

    common = dict(
        files=restored.files, owner=current, data_root=outputs.store.data_root, authorize=approve
    )
    view = OutputArtifacts(**common, source_identity=old_identity)
    try:
        with pytest.raises(PermissionError):
            OutputArtifacts(**common).reference(record["id"])
        assert (await view.list())[0]["identity"] == record["identity"]
        if first_save_fails:
            assert view.reference(record["id"])["save_status"] == "unknown"
            assert view._candidate(record).read_bytes() == b"before\n"
        saved = await view.save(record["id"])
        assert saved["identity"] == record["identity"]
        assert saved["expires_at"] == record["expires_at"]
        assert await view.read_saved(record["id"]) == b"before\n"
        assert requests[-1][1]["consumer_identity"]["generation"] == "new-generation"
        with pytest.raises(PermissionError, match="historical"):
            await view.capture("sample.txt", producer=PRODUCER)
        with pytest.raises(PermissionError, match="historical"):
            await view.queue_save(record["id"])

        async def deny(operation, details):
            return False

        view.authorize = deny
        with pytest.raises(PermissionError, match="not authorized"):
            await view.read_saved(record["id"])
        view.authorize = approve
        receipt = await view.transfer_to(record["id"], receiving.store, receiver=RECEIVER)
        session = await receiving.runtime.workspace.start()
        assert await session.read_bounded(Path(receipt["path"]), max_bytes=20) == b"before\n"
        assert receipt["source"]["identity"] == record["identity"]
        assert view.reference(record["id"])["expires_at"] == record["expires_at"]
    finally:
        await restored.aclose()
        await current.emergency_stop()
        await current.aclose()


@pytest.mark.asyncio
async def test_lost_publication_response_retains_unknown_input_without_replay(
    outputs, receiving, monkeypatch
):
    record = await saved_output(outputs)
    session = await receiving.runtime.workspace.start()
    execute = session.exec
    rename_calls = []

    async def lose_response(*args, **kwargs):
        result = await execute(*args, **kwargs)
        if "koder-output-input" in args:
            rename_calls.append(args)
            await asyncio.Event().wait()
        return result

    monkeypatch.setattr(session, "exec", lose_response)
    identifier = uuid.uuid4().hex
    with pytest.raises(OutputArtifactError, match="did not complete"):
        await outputs.store.transfer_to(
            record["id"], receiving.store, receiver=RECEIVER, transfer_id=identifier
        )
    assert len(rename_calls) == 1
    assert receiving.runtime.files.content.output_imports[0]["status"] == "unknown"
    assert receiving.runtime.prepared.input_budget.summary() is None
    assert (
        await session.read_bounded(Path(f"inputs/artifacts/{identifier}/payload"), max_bytes=20)
        == b"before\n"
    )


@pytest.mark.asyncio
async def test_explicit_queue_saves_frozen_content_only_during_ordinary_close(outputs):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    queued = await outputs.store.queue_save(record["id"])
    epoch = outputs.owner.epoch
    assert queued["save_status"] == "queued" and queued["save_epoch"] == epoch
    assert not outputs.store._saved(record).exists()
    assert await outputs.store.save_pending() == []
    session = await outputs.binding.runtime.workspace.start()
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"later workspace version"))
    await outputs.owner.begin_close()
    outputs.owner.consumers_closed = True
    result = await outputs.store.save_pending()
    assert result[0]["save_status"] == "saved"
    assert outputs.owner.epoch == epoch + 1
    assert outputs.store._saved(record).read_bytes() == b"before\n"
    assert [operation for operation, _ in outputs.approvals] == [
        "capture",
        "queue_save",
        "save_pending",
    ]


@pytest.mark.asyncio
async def test_intervening_epoch_change_invalidates_save_queue(outputs):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await outputs.store.queue_save(record["id"])
    await outputs.owner.lock_network("manual")
    await outputs.owner.clear_lock("manual")
    await outputs.owner.begin_close()
    outputs.owner.consumers_closed = True
    assert await outputs.store.save_pending() == []
    assert outputs.store.reference(record["id"])["save_status"] == "stale"
    assert not outputs.store._saved(record).exists()


@pytest.mark.asyncio
async def test_pending_save_rechecks_current_permissions_without_new_consent(outputs):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await outputs.store.queue_save(record["id"])

    async def deny(operation, details):
        assert operation == "save_pending" and details["save_epoch"] == record["epoch"]
        return False

    outputs.store.authorize = deny
    await outputs.owner.begin_close()
    outputs.owner.consumers_closed = True
    with pytest.raises(PermissionError, match="not authorized"):
        await outputs.store.save_pending()
    assert not outputs.store._saved(record).exists()


@pytest.mark.asyncio
async def test_emergency_stop_never_drains_output_save_queue(outputs):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await outputs.store.queue_save(record["id"])
    await outputs.owner.emergency_stop()
    assert await outputs.store.save_pending() == []
    assert not outputs.store._saved(record).exists()
    assert outputs.store.reference(record["id"])["save_status"] == "queued"


@pytest.mark.asyncio
async def test_close_deadline_is_not_extended_to_finish_queued_output(outputs):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await outputs.store.queue_save(record["id"])
    absolute = outputs.owner.absolute_expires_at

    async def delayed(operation, details):
        await asyncio.sleep(0.1)
        return True

    outputs.store.authorize = delayed
    await outputs.owner.begin_close(preservation_timeout_seconds=0.04)
    outputs.owner.consumers_closed = True
    with pytest.raises(asyncio.TimeoutError):
        await outputs.store.save_pending()
    assert not outputs.store._saved(record).exists()
    assert outputs.owner.absolute_expires_at == absolute


@pytest.mark.asyncio
async def test_queue_does_not_turn_unknown_save_into_automatic_replay(outputs, monkeypatch):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    original = output_artifacts._save_file
    calls = []

    def lose_result(*args):
        original(*args)
        calls.append(1)
        raise OSError("synthetic lost result")

    monkeypatch.setattr(output_artifacts, "_save_file", lose_result)
    with pytest.raises(OutputArtifactError, match="unconfirmed"):
        await outputs.store.save(record["id"])
    with pytest.raises(OutputArtifactError, match="reconcile the prior save"):
        await outputs.store.queue_save(record["id"])
    await outputs.owner.begin_close()
    outputs.owner.consumers_closed = True
    assert await outputs.store.save_pending() == []
    assert calls == [1]


@pytest.mark.asyncio
async def test_queued_artifact_expiry_is_not_extended_by_close(outputs):
    record = await outputs.store.capture("sample.txt", producer=PRODUCER)
    await outputs.store.queue_save(record["id"])
    live = outputs.store.files.content.outputs[0]
    live.update(created_at=time.time() - 2, expires_at=time.time() - 1)
    await outputs.owner.begin_close()
    outputs.owner.consumers_closed = True
    with pytest.raises(PermissionError, match="expired"):
        await outputs.store.save_pending()
    assert not outputs.store._saved(record).exists()
