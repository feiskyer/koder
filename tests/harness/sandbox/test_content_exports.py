from __future__ import annotations

import hashlib
import io
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from koder_agent.harness.sandbox.content import ContentLedger, snapshot_content_revision
from koder_agent.harness.sandbox.manifest import prepare_manifest
from koder_agent.harness.sandbox.workspace_io import WorkspaceConflictError, WorkspaceFiles
from tests.harness.sandbox.test_workspace_io import files as files


def durable_state(remote):
    return {
        "content": remote.content.state(),
        "imported": deepcopy(remote.prepared.imported),
    }


def restored_files(remote, state):
    return WorkspaceFiles(
        workspace=remote.workspace,
        prepared=replace(remote.prepared, imported=deepcopy(state["imported"])),
        read_state=remote.read_state,
        checkpoints=remote.checkpoints,
        authorize=remote.authorize,
        authorize_export=remote.authorize_export,
        content_state=state["content"],
    )


@pytest.mark.asyncio
async def test_export_persists_intent_before_host_write_and_baseline_after_each_item(files):
    session = await files.workspace.start()
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"first"))
    await session.write(Path("repo/windows.txt"), io.BytesIO(b"second"))
    saved = []

    async def persist():
        saved.append((durable_state(files.remote), (files.origin / "sample.txt").read_bytes()))

    files.remote.persist = persist
    await files.remote.export(
        ["sample.txt", "windows.txt"], host_checkpoints=files.host_checkpoints
    )
    first_intent = next(
        state
        for state, _ in saved
        if state["content"]["exports"][0]["items"][0]["status"] == "intent"
    )
    assert (
        first_intent["imported"]["repo/sample.txt"].sha256
        == hashlib.sha256(b"before\n").hexdigest()
    )
    assert saved[1][1] == b"before\n"
    after_first = saved[2][0]
    assert after_first["content"]["exports"][0]["items"][0]["status"] == "applied"
    assert after_first["content"]["exports"][0]["items"][1]["status"] == "pending"
    assert after_first["imported"]["repo/sample.txt"].sha256 == hashlib.sha256(b"first").hexdigest()
    assert saved[-1][0]["content"]["revision"] == 2
    assert not any((files.checkpoints.dir / "export-candidates").iterdir())


@pytest.mark.asyncio
async def test_failed_completion_receipt_recovers_applied_bytes_without_replaying(files):
    session = await files.workspace.start()
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"exported"))
    saved = None

    async def persist():
        nonlocal saved
        state = durable_state(files.remote)
        if state["content"]["exports"][0]["items"][0]["status"] == "applied":
            raise OSError("synthetic state write failure")
        saved = state

    files.remote.persist = persist
    with pytest.raises(OSError, match="state write failure"):
        await files.remote.export(["sample.txt"], host_checkpoints=files.host_checkpoints)
    assert (files.origin / "sample.txt").read_bytes() == b"exported"
    assert saved["content"]["exports"][0]["items"][0]["status"] == "intent"
    with pytest.raises(WorkspaceConflictError, match="persistence failed"):
        await files.remote.export(["sample.txt"], host_checkpoints=files.host_checkpoints)
    resumed = restored_files(files.remote, saved)
    await resumed.reconcile_exports(snapshot_revision=0)
    assert resumed.content.exports[0]["items"][0]["status"] == "applied"
    assert (
        resumed.prepared.imported["repo/sample.txt"].sha256
        == hashlib.sha256(b"exported").hexdigest()
    )
    assert resumed.content.reconciliation_required
    # This represents an old snapshot's contents. They must never overwrite the
    # new host baseline just because the crash happened before the receipt.
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"before\n"))
    with pytest.raises(ValueError, match="reconciliation-required"):
        await resumed.export(["sample.txt"], host_checkpoints=files.host_checkpoints)
    assert (files.origin / "sample.txt").read_bytes() == b"exported"


@pytest.mark.asyncio
@pytest.mark.parametrize("crash_after_write", [False, True])
async def test_deletion_recovery_distinguishes_pending_and_applied(
    files, monkeypatch, crash_after_write
):
    from koder_agent.harness.sandbox import workspace_io

    session = await files.workspace.start()
    await session.rm(Path("repo/sample.txt"))
    write = workspace_io._export_file

    def fail(path, data, expected, mode, recheck):
        if crash_after_write:
            write(path, data, expected, mode, recheck)
        raise OSError("synthetic interruption")

    monkeypatch.setattr(workspace_io, "_export_file", fail)
    with pytest.raises(OSError, match="interruption"):
        await files.remote.export(["sample.txt"], host_checkpoints=files.host_checkpoints)
    state = durable_state(files.remote)
    resumed = restored_files(files.remote, state)
    await resumed.reconcile_exports(snapshot_revision=0)
    assert resumed.content.exports[0]["items"][0]["status"] == (
        "applied" if crash_after_write else "pending"
    )
    assert (files.origin / "sample.txt").exists() is not crash_after_write


@pytest.mark.asyncio
async def test_partial_batch_preserves_candidate_and_later_user_edit(files, monkeypatch):
    from koder_agent.harness.sandbox import workspace_io

    session = await files.workspace.start()
    for path in ("sample.txt", "windows.txt", "new.txt"):
        await session.write(Path(f"repo/{path}"), io.BytesIO(b"candidate"))
    write = workspace_io._export_file

    def fail_second(path, data, expected, mode, recheck):
        if path.name == "windows.txt":
            path.write_bytes(b"later editor change")
        write(path, data, expected, mode, recheck)

    monkeypatch.setattr(workspace_io, "_export_file", fail_second)
    with pytest.raises(WorkspaceConflictError, match="host file changed"):
        await files.remote.export(
            ["sample.txt", "windows.txt", "new.txt"], host_checkpoints=files.host_checkpoints
        )
    await files.remote.reconcile_exports(snapshot_revision=1)
    items = files.remote.content.exports[0]["items"]
    assert [item["status"] for item in items] == ["applied", "conflict", "pending"]
    assert (files.origin / "windows.txt").read_bytes() == b"later editor change"
    assert not (files.origin / "new.txt").exists()
    candidate = files.remote._candidate_path(files.remote.content.exports[0], 1)
    assert candidate.read_bytes() == b"candidate"
    assert candidate.stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_export_preserves_modes_and_preview_does_not_write_host(files):
    session = await files.workspace.start()
    (files.origin / "sample.txt").chmod(0o755)
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"changed"))
    await session.write(Path("repo/new.txt"), io.BytesIO(b"new"))
    changes = await files.remote.changes(["sample.txt", "new.txt", "windows.txt"])
    assert [(item.path, item.kind) for item in changes] == [
        ("repo/sample.txt", "modified"),
        ("repo/new.txt", "added"),
    ]
    assert (files.origin / "sample.txt").read_bytes() == b"before\n"
    await files.remote.export(["sample.txt", "new.txt"], host_checkpoints=files.host_checkpoints)
    assert (files.origin / "sample.txt").stat().st_mode & 0o777 == 0o755
    assert (files.origin / "new.txt").stat().st_mode & 0o777 == 0o644


@pytest.mark.asyncio
async def test_run_as_materialized_group_bits_do_not_change_source_mode(tmp_path):
    from agents.sandbox.types import User

    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "input.txt").write_text("input")
    (origin / "input.txt").chmod(0o644)

    async def authorize(path):
        pass

    prepared = await prepare_manifest(
        origin=origin,
        staging_parent=tmp_path / "inputs",
        authorize_read=authorize,
        import_user=User(name="worker"),
    )
    try:
        entry = prepared.imported["repo/input.txt"]
        assert entry.source_mode == 0o644
        assert entry.materialized_mode == 0o664
    finally:
        prepared.cleanup()


@pytest.mark.asyncio
async def test_ledger_rejects_cross_owner_and_tampered_target(files):
    session = await files.workspace.start()
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"changed"))
    await files.remote.export(["sample.txt"], host_checkpoints=files.host_checkpoints)
    state = files.remote.content.state()
    with pytest.raises(ValueError, match="content ledger"):
        ContentLedger(files.prepared, owner="sibling", state=state)
    state["exports"][0]["items"][0]["target"] = "/unrelated/user/file"
    with pytest.raises(ValueError, match="input binding"):
        ContentLedger(files.prepared, owner=files.remote.namespace, state=state)


@pytest.mark.asyncio
async def test_candidate_tampering_and_staging_limit_never_write_host(files, monkeypatch):
    from koder_agent.harness.sandbox import workspace_io

    session = await files.workspace.start()
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"candidate"))
    monkeypatch.setattr(workspace_io, "MAX_EXPORT_BYTES", 3)
    with pytest.raises(ValueError, match="staging limit"):
        await files.remote.export(["sample.txt"], host_checkpoints=files.host_checkpoints)
    assert not files.remote.content.exports
    assert (files.origin / "sample.txt").read_bytes() == b"before\n"
    monkeypatch.setattr(workspace_io, "MAX_EXPORT_BYTES", 100)

    async def tamper_after_intent():
        batch = files.remote.content.exports[0]
        if batch["items"][0]["status"] == "intent":
            files.remote._candidate_path(batch, 0).write_bytes(b"tampered")

    files.remote.persist = tamper_after_intent
    with pytest.raises(WorkspaceConflictError, match="candidate changed"):
        await files.remote.export(["sample.txt"], host_checkpoints=files.host_checkpoints)
    assert (files.origin / "sample.txt").read_bytes() == b"before\n"


@pytest.mark.asyncio
async def test_recovery_rechecks_host_read_authority_before_inspecting_receipt(files, monkeypatch):
    from koder_agent.harness.sandbox import workspace_io

    session = await files.workspace.start()
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"candidate"))

    def interrupted(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(workspace_io, "_export_file", interrupted)
    with pytest.raises(OSError):
        await files.remote.export(["sample.txt"], host_checkpoints=files.host_checkpoints)

    async def deny_read(tool, args):
        assert tool == "read_file"
        raise PermissionError("current policy denies target read")

    files.remote.authorize_export = deny_read
    with pytest.raises(PermissionError, match="current policy"):
        await files.remote.reconcile_exports(snapshot_revision=0)
    assert files.remote.content.exports[0]["items"][0]["status"] == "unknown"


def test_snapshot_revision_uses_the_selected_descriptor():
    record = {
        "sandbox_state": {"snapshot": {"id": "old"}},
        "snapshots": {"old": {"content_revision": 1}, "new": {"content_revision": 3}},
    }
    assert snapshot_content_revision(record) == 1
    record["sandbox_state"]["snapshot"] = {"id": "new"}
    assert snapshot_content_revision(record) == 3
