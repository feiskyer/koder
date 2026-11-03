from __future__ import annotations

import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from koder_agent.harness.checkpoint import CheckpointStore, WorkspaceCheckpointStore
from koder_agent.harness.sandbox.manifest import prepare_manifest
from koder_agent.harness.sandbox.sessions import SandboxWorkspace
from koder_agent.harness.sandbox.workspace_io import WorkspaceConflictError, WorkspaceFiles
from koder_agent.tools.file_state import ReadFileState


@pytest_asyncio.fixture
async def files(tmp_path):
    if sys.platform == "win32":
        pytest.skip("Unix-local runtime requires POSIX")
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "sample.txt").write_text("before\n")
    (origin / "windows.txt").write_bytes(b"before\r\n")
    (origin / "image.bin").write_bytes(b"\xff\x00")

    async def allow_read(_path):
        return None

    denied = set()

    async def authorize(_tool, args):
        if args.get("path") in denied:
            raise PermissionError("synthetic path denial")

    prepared = await prepare_manifest(
        origin=origin,
        staging_parent=tmp_path / "inputs",
        authorize_read=allow_read,
    )
    prepared.manifest.root = str(tmp_path / "compute")
    workspace = SandboxWorkspace(
        client=UnixLocalSandboxClient(inherit_host_environment=False),
        manifest=prepared.manifest,
    )
    checkpoints = WorkspaceCheckpointStore("workspace", root=tmp_path / "checkpoints")
    read_state = ReadFileState()
    remote = WorkspaceFiles(
        workspace=workspace,
        prepared=prepared,
        checkpoints=checkpoints,
        read_state=read_state,
        authorize=authorize,
        authorize_export=authorize,
    )
    remote.begin_turn()
    try:
        yield SimpleNamespace(
            remote=remote,
            workspace=workspace,
            origin=origin,
            prepared=prepared,
            denied=denied,
            read_state=read_state,
            checkpoints=checkpoints,
            host_checkpoints=CheckpointStore("host", root=tmp_path / "checkpoints"),
        )
    finally:
        await workspace.aclose()
        prepared.cleanup()


PATCH = """*** Begin Patch
*** Update File: sample.txt
@@
-before
+after
*** End Patch
"""


@pytest.mark.asyncio
async def test_remote_patch_leaves_host_unchanged_and_rewinds_from_saved_preimage(files):
    assert "before" in await files.remote.read("sample.txt")
    assert await files.remote.apply_patch(PATCH) == "Done!"
    assert "after" in await files.remote.read("sample.txt")
    assert (files.origin / "sample.txt").read_text() == "before\n"
    assert await files.remote.rewind(0) == ["repo/sample.txt"]
    assert "before" in await files.remote.read("sample.txt")
    assert await files.remote.rewind(0) == []
    with pytest.raises(TypeError, match="sandbox"):
        files.checkpoints.restore_to(0)


@pytest.mark.asyncio
async def test_change_preview_discovers_new_and_deleted_project_files(files):
    session = await files.workspace.start()
    await session.write(Path("repo/created.txt"), io.BytesIO(b"new-content"))
    await session.rm(Path("repo/sample.txt"))
    changes = await files.remote.changes()
    assert {(item.path, item.kind) for item in changes} == {
        ("repo/created.txt", "added"),
        ("repo/sample.txt", "deleted"),
    }
    assert (files.origin / "sample.txt").read_text() == "before\n"
    assert not (files.origin / "created.txt").exists()


@pytest.mark.asyncio
async def test_relative_parent_path_can_reach_outputs_but_not_leave_workspace(files):
    await files.remote.apply_patch(
        "*** Begin Patch\n*** Add File: ../outputs/report.txt\n+artifact\n*** End Patch\n"
    )
    assert "artifact" in await files.remote.read("../outputs/report.txt")
    with pytest.raises(ValueError, match="stay inside"):
        await files.remote.read("../../outside.txt")
    assert not (files.origin / "outputs/report.txt").exists()


@pytest.mark.asyncio
async def test_unread_partial_stale_and_compacted_reads_cannot_authorize_patch(files):
    with pytest.raises(WorkspaceConflictError, match="complete current"):
        await files.remote.apply_patch(PATCH)
    await files.remote.read("sample.txt", max_chars=5)
    with pytest.raises(WorkspaceConflictError):
        await files.remote.apply_patch(PATCH)
    await files.remote.read("sample.txt")
    files.read_state.invalidate_all()
    with pytest.raises(WorkspaceConflictError):
        await files.remote.apply_patch(PATCH)
    await files.remote.read("sample.txt")
    session = await files.workspace.start()
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"edited elsewhere\n"))
    with pytest.raises(WorkspaceConflictError):
        await files.remote.apply_patch(PATCH)


@pytest.mark.asyncio
async def test_later_denied_patch_operation_prevents_all_writes(files):
    await files.remote.read("sample.txt")
    files.denied.add("repo/denied.txt")
    patch = PATCH.replace("*** End Patch", "*** Add File: denied.txt\n+denied\n*** End Patch")
    with pytest.raises(PermissionError):
        await files.remote.apply_patch(patch)
    assert "before" in await files.remote.read("sample.txt")
    assert files.checkpoints.contents_after(0) == {}


@pytest.mark.asyncio
async def test_export_preserves_host_edits_and_records_host_checkpoint(files):
    await files.remote.read("sample.txt")
    await files.remote.apply_patch(PATCH)
    path = files.origin / "sample.txt"
    path.write_text("user's later edit\n")
    with pytest.raises(WorkspaceConflictError, match="host file changed"):
        await files.remote.export(["sample.txt"], host_checkpoints=files.host_checkpoints)
    assert path.read_text() == "user's later edit\n"
    path.write_text("before\n")
    assert await files.remote.export(["sample.txt"], host_checkpoints=files.host_checkpoints) == [
        str(path)
    ]
    assert path.read_text() == "after\n"
    assert await files.remote.export(["sample.txt"], host_checkpoints=files.host_checkpoints) == [
        str(path)
    ]
    files.host_checkpoints.restore_to(0)
    assert path.read_text() == "before\n"


@pytest.mark.asyncio
async def test_new_file_and_deletion_are_restored_with_tombstones(files):
    await files.remote.read("sample.txt")
    await files.remote.apply_patch("""*** Begin Patch
*** Delete File: sample.txt
*** Add File: new.txt
+created
*** End Patch
""")
    await files.remote.export(["sample.txt", "new.txt"], host_checkpoints=files.host_checkpoints)
    assert not (files.origin / "sample.txt").exists()
    assert (files.origin / "new.txt").read_text() == "created"
    await files.remote.export(["sample.txt"], host_checkpoints=files.host_checkpoints)
    await files.remote.rewind(0)
    assert "before" in await files.remote.read("sample.txt")
    with pytest.raises(FileNotFoundError):
        await files.remote.read("new.txt")


@pytest.mark.asyncio
async def test_binary_artifact_export(files):
    session = await files.workspace.start()
    await session.write(Path("repo/image.bin"), io.BytesIO(b"\x89PNG\xff"))
    await files.remote.export(["image.bin"], host_checkpoints=files.host_checkpoints)
    assert (files.origin / "image.bin").read_bytes() == b"\x89PNG\xff"


@pytest.mark.asyncio
async def test_export_audit_begin_is_durable_before_host_write(files, tmp_path, monkeypatch):
    import json
    import sqlite3

    from koder_agent.harness.sandbox import workspace_io
    from koder_agent.harness.sandbox.audit import AuditEvent, EventLog

    await files.remote.read("sample.txt")
    await files.remote.apply_patch(PATCH)
    log = EventLog(tmp_path / "file-audit.sqlite")
    write = workspace_io._export_file

    async def audit(operation_id, result, relative, size):
        await log.emit(
            AuditEvent(
                "file_export",
                "owner",
                "generation",
                "RUN",
                1,
                result,
                operation_id=operation_id,
                request_bytes=size,
            )
        )

    def checked_write(*args):
        with sqlite3.connect(log.path) as db:
            events = [json.loads(row[0]) for row in db.execute("SELECT payload FROM events")]
        assert [event["result"] for event in events] == ["begin"]
        assert args[0].read_text() == "before\n"
        return write(*args)

    monkeypatch.setattr(workspace_io, "_export_file", checked_write)
    try:
        await files.remote.export(
            ["sample.txt"], host_checkpoints=files.host_checkpoints, audit=audit
        )
        rows = await log.recent("owner", "generation")
        assert {row["result"] for row in rows} == {"begin", "success"}
        assert len({row["operation_id"] for row in rows}) == 1
        assert (files.origin / "sample.txt").read_text() == "after\n"
    finally:
        await log.aclose()


@pytest.mark.asyncio
async def test_export_audit_failure_blocks_next_write_and_keeps_applied_receipt(files):
    await files.remote.read("sample.txt")
    await files.remote.apply_patch(PATCH)
    await files.remote.apply_patch(
        "*** Begin Patch\n*** Add File: second.txt\n+second\n*** End Patch\n"
    )

    async def unavailable(operation_id, result, relative, size):
        if result == "success":
            raise OSError("audit unavailable after the first write")

    with pytest.raises(OSError, match="audit unavailable"):
        await files.remote.export(
            ["sample.txt", "second.txt"],
            host_checkpoints=files.host_checkpoints,
            audit=unavailable,
        )
    assert (files.origin / "sample.txt").read_text() == "after\n"
    assert not (files.origin / "second.txt").exists()
    assert [item["status"] for item in files.remote.content.exports[-1]["items"]] == [
        "applied",
        "pending",
    ]


@pytest.mark.asyncio
async def test_export_audit_begin_failure_never_changes_host(files):
    await files.remote.read("sample.txt")
    await files.remote.apply_patch(PATCH)

    async def unavailable(*args):
        raise OSError("audit unavailable before write")

    with pytest.raises(OSError, match="audit unavailable"):
        await files.remote.export(
            ["sample.txt"], host_checkpoints=files.host_checkpoints, audit=unavailable
        )
    assert (files.origin / "sample.txt").read_text() == "before\n"
    await files.remote.reconcile_exports(snapshot_revision=0)
    assert files.remote.content.exports[-1]["items"][0]["status"] == "pending"


@pytest.mark.asyncio
async def test_remote_patch_preserves_existing_crlf(files):
    await files.remote.read("windows.txt")
    await files.remote.apply_patch(PATCH.replace("sample.txt", "windows.txt"))
    session = await files.workspace.start()
    with await session.read(Path("repo/windows.txt")) as stream:
        assert stream.read() == b"after\r\n"


@pytest.mark.asyncio
async def test_remote_write_permission_does_not_authorize_host_export(files):
    await files.remote.read("sample.txt")
    await files.remote.apply_patch(PATCH)
    files.remote.authorize_export = None
    with pytest.raises(PermissionError, match="separate authorization"):
        await files.remote.export(["sample.txt"], host_checkpoints=files.host_checkpoints)
    assert (files.origin / "sample.txt").read_text() == "before\n"
