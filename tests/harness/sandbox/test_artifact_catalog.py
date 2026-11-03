"""Independent saved bytes are readable with only the owned on-disk catalog."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import threading
import time
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.persistence import PermissionStore
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.harness.sandbox import artifact_catalog
from koder_agent.harness.sandbox.artifact_catalog import ArtifactCatalog, ArtifactCatalogError
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.config import SandboxConfigV1
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.output_artifacts import OutputArtifacts
from koder_agent.harness.sandbox.profile import write_json
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox.sessions import SandboxWorkspace
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)

PAYLOAD = b"saved report\x00\xff\x80"
_DEFAULT_AUTH = object()


@pytest_asyncio.fixture
async def archived(tmp_path, monkeypatch, request):
    """Finish actual SDK capture/save/close, returning no runtime or control object."""
    options = getattr(request, "param", {})
    origin = tmp_path / "project"
    origin.mkdir()
    (origin / "report.bin").write_bytes(PAYLOAD)
    monkeypatch.chdir(origin)

    async def approve(*args):
        return True

    token = set_tool_permission_context(
        PermissionService.default(
            workspace_root=origin,
            mode=PermissionMode.BYPASS,
            store=PermissionStore(tmp_path / "permissions.json"),
        ),
        approver=approve,
    )
    history = EnhancedSQLiteSession("catalog-session", db_path=tmp_path / "history.sqlite")
    runtime = await ManagedSandbox.from_settings(
        origin=origin,
        history=history,
        data_root=tmp_path / "workspace",
        allowed_tools=[
            SimpleNamespace(name=name) for name in ("read_file", "write_file", "run_shell")
        ],
        overrides={"enabled": True, "backend": "unix-local", "networkAccess": True},
    )
    audit = EventLog(tmp_path / "artifact-audit.sqlite")

    async def persist(_):
        pass

    async def terminate():
        return StopResult("confirmed-deleted", "archive_fixture_closed")

    async def done():
        pass

    owner = WorkspaceControl(
        WorkspaceIdentity("source-runtime", history.session_id, "main", "source-generation"),
        ExecutionPlan("test", "policy", SandboxConfigV1(), "HostToolsOnly"),
        audit=audit,
        persist=persist,
        terminate=terminate,
    )
    try:
        await runtime.prepare()
        await owner.begin_start()
        await owner.enter_setup()
        await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
        store = OutputArtifacts(
            files=runtime.files,
            owner=owner,
            data_root=runtime.data_root / "output-artifacts",
            authorize=approve,
        )
        record = await store.capture(
            "report.bin", producer={"kind": "user", "name": "capture", "operation_id": "fixture"}
        )
        records = [record]
        if options.get("second_output"):
            records.append(
                await store.capture(
                    "report.bin",
                    producer={"kind": "user", "name": "capture", "operation_id": "second"},
                )
            )
        if options.get("save", True):
            records = [await store.save(item["id"]) for item in records]
        record = records[0]
        result = SimpleNamespace(
            data_root=runtime.data_root,
            origin=origin,
            session_id=history.session_id,
            node_id="main",
            record=record,
            records=records,
            runtime_ref=weakref.ref(runtime),
            owner_ref=weakref.ref(owner),
        )
        if options.get("retain_runtime"):
            result.closed_runtime = runtime
    finally:
        await runtime.aclose()
        await owner.emergency_stop()
        await owner.aclose()
        if options.get("retain_runtime"):
            runtime.control = owner
        await audit.aclose()
        history.close()
        reset_tool_permission_context(token)
    return result


async def catalog(archived, *, authorize=_DEFAULT_AUTH, **changes):
    async def approve(*args):
        return True

    return await ArtifactCatalog.load(
        **{
            "data_root": archived.data_root,
            "origin": archived.origin,
            "session_id": archived.session_id,
            "node_id": archived.node_id,
            "authorize": approve if authorize is _DEFAULT_AUTH else authorize,
            **changes,
        }
    )


def alter_state(archived, change):
    path = archived.data_root / "state.json"
    state = json.loads(path.read_text())
    change(state)
    write_json(path, state)


@pytest.mark.asyncio
async def test_disk_catalog_reads_exact_saved_bytes_after_all_runtime_objects_are_gone(
    archived, monkeypatch
):
    async with asyncio.timeout(3):
        while archived.runtime_ref() is not None or archived.owner_ref() is not None:
            gc.collect()
            await asyncio.sleep(0.01)
    start = AsyncMock(side_effect=AssertionError("catalog must never start compute"))
    monkeypatch.setattr(SandboxWorkspace, "start", start)
    monkeypatch.setattr(
        ManagedSandbox,
        "from_settings",
        AsyncMock(side_effect=AssertionError("catalog must not create a runtime")),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("catalog must not reconstruct WorkspaceControl")

    monkeypatch.setattr(WorkspaceControl, "__init__", forbidden)
    calls = []

    async def authorize(operation, details):
        calls.append((operation, details))
        return True

    before = (archived.data_root / "state.json").read_bytes()
    current = await catalog(archived, authorize=authorize)
    record = archived.record
    assert await current.list(generation=record["identity"]["generation"]) == [record]
    assert await current.reference(record["id"]) == record
    assert (
        await current.read_saved(record["id"], generation=record["identity"]["generation"])
        == PAYLOAD
    )
    assert (archived.data_root / "state.json").read_bytes() == before
    assert [operation for operation, _ in calls] == ["list", "reference", "reference", "read_saved"]
    start.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["origin", "session_id", "node_id"])
async def test_catalog_cannot_be_loaded_as_another_project_conversation_or_node(
    archived, scope, tmp_path
):
    value = tmp_path / "other-project" if scope == "origin" else "other"
    with pytest.raises(PermissionError):
        await catalog(archived, **{scope: value})


@pytest.mark.asyncio
async def test_exact_generation_is_checked_and_default_unique_id_is_allowed(archived):
    current = await catalog(archived)
    with pytest.raises(PermissionError, match="different generation"):
        await current.reference(archived.record["id"], generation="wrong-generation")
    assert await current.list(generation="wrong-generation") == []
    assert await current.read_saved(archived.record["id"]) == PAYLOAD


@pytest.mark.asyncio
async def test_expired_saved_versions_cannot_be_retrieved(archived):
    def expire(state):
        state["content"]["outputs"][0].update(
            created_at=time.time() - 3, expires_at=time.time() - 1
        )

    alter_state(archived, expire)
    current = await catalog(archived)
    assert await current.list() == []
    with pytest.raises(PermissionError, match="expired"):
        await current.reference(archived.record["id"])
    with pytest.raises(PermissionError, match="expired"):
        await current.read_saved(archived.record["id"])


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["list", "reference", "read_saved"])
async def test_current_authorization_is_required_on_every_use(archived, operation, monkeypatch):
    async def deny(name, details):
        return False

    current = await catalog(archived, authorize=deny)
    read = AsyncMock(side_effect=AssertionError("denied read reached storage"))
    monkeypatch.setattr(artifact_catalog, "run_sync_owned", read)
    method = getattr(current, operation)
    with pytest.raises(PermissionError, match="not authorized"):
        await method(*(() if operation == "list" else (archived.record["id"],)))
    read.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_authorization_callback_is_not_a_capability_grant(archived):
    current = await catalog(archived, authorize=None)
    with pytest.raises(PermissionError):
        await current.read_saved(archived.record["id"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damage", ["hash", "size", "delete", "bytes", "file-symlink", "directory-symlink"]
)
async def test_integrity_and_owned_ordinary_path_are_checked_every_time(archived, damage, tmp_path):
    path = archived.data_root / "output-artifacts" / "saved" / archived.record["id"]
    if damage == "hash":
        alter_state(archived, lambda state: state["content"]["outputs"][0].update(sha256="0" * 64))
    elif damage == "size":
        alter_state(
            archived, lambda state: state["content"]["outputs"][0].update(size=len(PAYLOAD) + 1)
        )
    elif damage == "delete":
        path.unlink()
    elif damage == "bytes":
        path.write_bytes(b"changed")
    elif damage == "file-symlink":
        path.unlink()
        path.symlink_to(archived.origin / "report.bin")
    else:
        original = tmp_path / "moved-saved"
        path.parent.rename(original)
        path.parent.symlink_to(original, target_is_directory=True)
    current = await catalog(archived)
    for method, args in (
        (current.list, ()),
        (current.reference, (archived.record["id"],)),
        (current.read_saved, (archived.record["id"],)),
    ):
        with pytest.raises(ArtifactCatalogError, match="integrity"):
            await method(*args)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("saved_location", "../elsewhere"),
        ("saved_location", "/tmp/elsewhere"),
        ("id", "../../outside"),
        ("path", "../outside"),
        ("identity", {"runtime_id": "bad"}),
    ],
)
async def test_record_paths_and_identity_use_the_existing_ledger_validator(archived, field, value):
    alter_state(archived, lambda state: state["content"]["outputs"][0].update({field: value}))
    with pytest.raises(ArtifactCatalogError, match="output metadata"):
        await catalog(archived)


@pytest.mark.asyncio
async def test_namespace_cannot_redirect_a_catalog_to_another_workspace(archived):
    alter_state(
        archived, lambda state: state["content"].update(owner="/tmp/other/checkpoints/remote")
    )
    with pytest.raises(ArtifactCatalogError, match="namespace"):
        await catalog(archived)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["symlink", "directory", "oversized", "invalid-json"])
async def test_catalog_state_must_be_a_bounded_ordinary_file(archived, kind, monkeypatch):
    path = archived.data_root / "state.json"
    if kind in {"symlink", "directory"}:
        target = path.with_name("state-original.json")
        path.rename(target)
        path.symlink_to(target) if kind == "symlink" else path.mkdir()
    elif kind == "oversized":
        monkeypatch.setattr(artifact_catalog, "MAX_CATALOG_STATE_BYTES", 64)
    else:
        path.write_text("not JSON")
    with pytest.raises(ArtifactCatalogError):
        await catalog(archived)


@pytest.mark.asyncio
async def test_unconfirmed_save_does_not_fall_back_to_snapshot_or_existing_bytes(archived):
    alter_state(
        archived, lambda state: state["content"]["outputs"][0].update(save_status="unknown")
    )
    current = await catalog(archived)
    assert await current.list() == []
    with pytest.raises(ArtifactCatalogError, match="no confirmed independent save"):
        await current.read_saved(archived.record["id"])


@pytest.mark.asyncio
async def test_returned_metadata_and_callback_arguments_cannot_mutate_catalog(archived):
    async def mutate(operation, details):
        if "sha256" in details:
            details["sha256"] = "0" * 64
        return True

    current = await catalog(archived, authorize=mutate)
    record = await current.reference(archived.record["id"])
    record["sha256"] = "0" * 64
    assert await current.read_saved(archived.record["id"]) == PAYLOAD
    assert await current.reference(archived.record["id"]) == archived.record


@pytest.mark.asyncio
async def test_catalog_rechecks_saved_bytes_after_an_earlier_successful_read(archived):
    current = await catalog(archived)
    assert await current.read_saved(archived.record["id"]) == PAYLOAD
    blob = archived.data_root / "output-artifacts" / "saved" / archived.record["id"]
    blob.write_bytes(b"different bytes after first read")
    with pytest.raises(ArtifactCatalogError, match="integrity"):
        await current.reference(archived.record["id"])


@pytest.mark.asyncio
async def test_catalog_never_writes_an_older_state_over_a_concurrent_host_update(archived):
    current = None

    async def approve(operation, details):
        alter_state(archived, lambda state: state.update(catalog_test_newer_state=True))
        return True

    current = await catalog(archived, authorize=approve)
    assert await current.read_saved(archived.record["id"]) == PAYLOAD
    state = json.loads((archived.data_root / "state.json").read_text())
    assert state["catalog_test_newer_state"] is True


@pytest.mark.asyncio
async def test_catalog_rechecks_original_expiry_after_current_authorization(archived, monkeypatch):
    expiry = time.time() + 20
    alter_state(archived, lambda state: state["content"]["outputs"][0].update(expires_at=expiry))

    async def authorize(operation, details):
        monkeypatch.setattr(artifact_catalog.time, "time", lambda: expiry + 1)
        return True

    current = await catalog(archived, authorize=authorize)
    with pytest.raises(PermissionError, match="expired"):
        await current.read_saved(archived.record["id"])


@pytest.mark.asyncio
async def test_existing_control_metadata_cannot_rebind_catalog_node(archived):
    alter_state(
        archived,
        lambda state: state.update(
            control={"identity": {"session_id": archived.session_id, "node_id": "other-node"}}
        ),
    )
    with pytest.raises(PermissionError, match="another owner"):
        await catalog(archived)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["imported", "source_roots"])
async def test_missing_source_binding_evidence_is_not_guessed(archived, field):
    alter_state(archived, lambda state: state.pop(field))
    with pytest.raises(ArtifactCatalogError, match="source bindings"):
        await catalog(archived)


@pytest_asyncio.fixture
async def archive_audit(tmp_path):
    audit = EventLog(tmp_path / "current-session-audit.sqlite")
    try:
        yield audit
    finally:
        await audit.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("archived", [{"save": False}], indirect=True)
async def test_archive_saves_frozen_candidate_without_compute(archived, archive_audit, monkeypatch):
    gc.collect()
    assert archived.runtime_ref() is None and archived.owner_ref() is None
    start = AsyncMock(side_effect=AssertionError("must not start compute"))
    monkeypatch.setattr(SandboxWorkspace, "start", start)
    monkeypatch.setattr(ManagedSandbox, "from_settings", start)
    monkeypatch.setattr(WorkspaceControl, "__init__", lambda *a, **kw: pytest.fail("new control"))
    before = json.loads((archived.data_root / "state.json").read_text())
    (archived.origin / "report.bin").write_bytes(b"later host bytes")
    current = await catalog(archived, audit=archive_audit)
    saved = await current.save(archived.record["id"])
    assert saved["save_status"] == "saved"
    assert saved["identity"] == archived.record["identity"]
    assert saved["expires_at"] == archived.record["expires_at"]
    assert await (await catalog(archived)).read_saved(saved["id"]) == PAYLOAD
    after = json.loads((archived.data_root / "state.json").read_text())
    before["content"]["outputs"] = after["content"]["outputs"]
    assert after == before
    start.assert_not_awaited()
    events = await archive_audit.recent(
        WorkspaceIdentity(**saved["identity"]).owner_id, saved["identity"]["generation"]
    )
    assert any(item["kind"] == "artifact_save" and item["result"] == "success" for item in events)


@pytest.mark.asyncio
@pytest.mark.parametrize("archived", [{"save": False, "second_output": True}], indirect=True)
async def test_two_archives_preserve_each_others_output_receipts(archived, archive_audit):
    first = await catalog(archived, audit=archive_audit)
    second = await catalog(archived, audit=archive_audit)
    saved = await asyncio.gather(
        first.save(archived.records[0]["id"]), second.save(archived.records[1]["id"])
    )
    loaded = await catalog(archived)
    for record in saved:
        assert await loaded.read_saved(record["id"]) == PAYLOAD
    assert {item["id"] for item in await loaded.list()} == {item["id"] for item in saved}


@pytest.mark.asyncio
@pytest.mark.parametrize("archived", [{"save": False}], indirect=True)
async def test_archive_reconciles_moved_bytes_after_receipt_failure(
    archived, archive_audit, monkeypatch
):
    from koder_agent.harness.sandbox import state_store
    from koder_agent.harness.sandbox.output_artifacts import OutputArtifactError

    write, move = state_store.write_json, artifact_catalog._save_file
    moves = []
    failed = False

    def fail_saved_receipt(path, payload):
        nonlocal failed
        if not failed and payload["content"]["outputs"][0]["save_status"] == "saved":
            failed = True
            raise OSError("synthetic failed receipt")
        write(path, payload)

    def save_once(*args):
        moves.append(args[0])
        move(*args)

    monkeypatch.setattr(state_store, "write_json", fail_saved_receipt)
    monkeypatch.setattr(artifact_catalog, "_save_file", save_once)
    current = await catalog(archived, audit=archive_audit)
    with pytest.raises(OutputArtifactError, match="unconfirmed"):
        await current.save(archived.record["id"])
    state = json.loads((archived.data_root / "state.json").read_text())
    assert state["content"]["outputs"][0]["save_status"] == "unknown"
    loaded = await catalog(archived, audit=archive_audit)
    result = await loaded.reconcile(archived.record["id"])
    assert result["save_status"] == "saved" and len(moves) == 1
    assert await loaded.read_saved(result["id"]) == PAYLOAD


@pytest.mark.asyncio
@pytest.mark.parametrize("archived", [{"save": False}], indirect=True)
async def test_archive_cancel_joins_owned_file_write_and_keeps_actual_receipt(
    archived, archive_audit, monkeypatch
):
    moved, release = threading.Event(), threading.Event()
    move = artifact_catalog._save_file

    def hold_after_move(*args):
        move(*args)
        moved.set()
        assert release.wait(5)

    monkeypatch.setattr(artifact_catalog, "_save_file", hold_after_move)
    current = await catalog(archived, audit=archive_audit)
    task = asyncio.create_task(current.save(archived.record["id"]))
    try:
        assert await asyncio.to_thread(moved.wait, 5)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    loaded = await catalog(archived)
    assert await loaded.read_saved(archived.record["id"]) == PAYLOAD


@pytest.mark.asyncio
@pytest.mark.parametrize("archived", [{"save": False}], indirect=True)
@pytest.mark.parametrize("damage", ["missing", "corrupt", "fifo", "symlink"])
async def test_archive_never_reconstructs_or_reads_special_candidates(
    archived, archive_audit, damage
):
    from koder_agent.harness.sandbox.output_artifacts import OutputArtifactError

    path = archived.data_root / "output-artifacts/candidates" / archived.record["id"]
    path.unlink()
    if damage == "corrupt":
        path.write_bytes(b"wrong")
    elif damage == "fifo":
        os.mkfifo(path)
    elif damage == "symlink":
        path.symlink_to(archived.origin / "report.bin")
    current = await catalog(archived, audit=archive_audit)
    async with asyncio.timeout(5):
        with pytest.raises(OutputArtifactError, match="unconfirmed"):
            await current.save(archived.record["id"])
    assert not (archived.data_root / "output-artifacts/saved" / archived.record["id"]).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("archived", [{"save": False}], indirect=True)
async def test_archive_rejects_new_control_after_consent_before_touching_bytes(
    archived, archive_audit
):
    from koder_agent.harness.sandbox.sessions import SandboxSessionError

    before = (archived.data_root / "state.json").read_bytes()

    async def authorize(operation, details):
        if operation == "save":
            identity = {**archived.record["identity"], "generation": "new-generation"}
            write_json(archived.data_root / "control.json", {"identity": identity})
        return True

    current = await catalog(archived, audit=archive_audit, authorize=authorize)
    with pytest.raises(SandboxSessionError, match="generation"):
        await current.save(archived.record["id"])
    assert (archived.data_root / "state.json").read_bytes() == before
    assert (
        archived.data_root / "output-artifacts/candidates" / archived.record["id"]
    ).read_bytes() == PAYLOAD
