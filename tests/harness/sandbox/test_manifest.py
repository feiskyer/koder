from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from koder_agent.harness.sandbox.config import InputLimits
from koder_agent.harness.sandbox.manifest import prepare_manifest, workspace_relative_path
from koder_agent.harness.sandbox.sessions import SandboxWorkspace


async def _allow(_path):
    return None


@pytest.mark.asyncio
async def test_imported_project_grants_run_as_user_the_source_owner_permissions(tmp_path):
    from agents.sandbox.types import User

    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "writable.txt").write_text("write")
    (origin / "readonly.txt").write_text("read")
    (origin / "readonly.txt").chmod(0o400)
    user = User(name="worker")
    prepared = await prepare_manifest(
        origin=origin,
        staging_parent=tmp_path / "inputs",
        authorize_read=_allow,
        import_user=user,
    )
    try:
        repo = prepared.manifest.entries["repo"]
        assert repo.group == user
        assert repo.permissions.group == repo.permissions.owner
        assert repo.children["writable.txt"].group == user
        assert repo.children["writable.txt"].permissions.group & 2
        assert repo.children["readonly.txt"].permissions.group == 4
        assert prepared.imported["repo/readonly.txt"].mode == 0o400
    finally:
        prepared.cleanup()


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="Unix-local runtime requires POSIX")
async def test_import_preserves_dirty_binary_and_executable_files_and_reports_exclusions(tmp_path):
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "image.bin").write_bytes(b"\xff\x00\x01")
    (origin / "run.sh").write_text("#!/bin/sh\nprintf changed\n")
    (origin / "run.sh").chmod(0o755)
    (origin / ".env").write_text("synthetic-source-secret")
    (origin / "node_modules").mkdir()
    (origin / "node_modules" / "skip.js").write_text("unused")
    prepared = await prepare_manifest(
        origin=origin,
        staging_parent=tmp_path / "inputs",
        authorize_read=_allow,
    )
    prepared.manifest.root = str(tmp_path / "compute")
    (origin / "run.sh").write_text("new user edit after import")
    workspace = SandboxWorkspace(
        client=UnixLocalSandboxClient(inherit_host_environment=False),
        manifest=prepared.manifest,
    )
    try:
        session = await workspace.start()
        with await session.read(Path("repo/image.bin")) as stream:
            assert stream.read() == b"\xff\x00\x01"
        result = await session.exec("./repo/run.sh", shell=True, timeout=5)
        assert result.exit_code == 0
        assert result.stdout == b"changed"
        assert "repo/.env" in prepared.excluded
        assert "repo/node_modules" in prepared.excluded
        assert "synthetic-source-secret" not in json.dumps(workspace.serialize_state())
        assert (origin / "run.sh").read_text() == "new user edit after import"
    finally:
        await workspace.aclose()
        prepared.cleanup()


@pytest.mark.asyncio
async def test_rejected_source_is_not_copied(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "denied.txt").write_text("private-input")
    checked = []

    async def authorize(path):
        checked.append(path)
        if path.name == "denied.txt":
            raise PermissionError("input denied")

    staging = tmp_path / "inputs"
    with pytest.raises(PermissionError, match="input denied"):
        await prepare_manifest(origin=origin, staging_parent=staging, authorize_read=authorize)
    assert checked == [origin, origin / "denied.txt"]
    assert list(staging.iterdir()) == []


@pytest.mark.asyncio
async def test_manifest_materializes_explicit_local_sources_and_synthetic_entries(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "notes.txt").write_text("notes")
    prepared = await prepare_manifest(
        origin=origin,
        staging_parent=tmp_path / "inputs",
        authorize_read=_allow,
        import_project=False,
        manifest_data={
            "entries": {
                "data.txt": {"type": "local_file", "src": "notes.txt"},
                "output": {"type": "dir"},
                "task.md": {"type": "file", "content": "inspect data.txt"},
            },
            "environment": {"value": {"LANG": "C"}},
        },
    )
    try:
        assert prepared.imported["data.txt"].source == origin / "notes.txt"
        assert set(prepared.manifest.entries) == {"data.txt", "output", "task.md"}
        assert await prepared.manifest.environment.resolve() == {"LANG": "C"}
        json.dumps(prepared.manifest.model_dump(mode="json"))
    finally:
        prepared.cleanup()


@pytest.mark.parametrize("path", ("../other", "/etc/passwd", "C:\\data.txt", "", "."))
def test_workspace_paths_reject_host_and_parent_paths(path):
    with pytest.raises(ValueError):
        workspace_relative_path(path)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local_file", "local_dir"])
async def test_explicit_home_sources_are_expanded_before_authorization(tmp_path, monkeypatch, kind):
    home = tmp_path / "home"
    home.mkdir()
    (home / "notes.txt").write_text("home input")
    origin = tmp_path / "project"
    origin.mkdir()
    monkeypatch.setenv("HOME", str(home))
    checked = []

    async def authorize(path):
        checked.append(path)

    source = "~/notes.txt" if kind == "local_file" else "~"
    prepared = await prepare_manifest(
        origin=origin,
        staging_parent=tmp_path / "inputs",
        authorize_read=authorize,
        import_project=False,
        manifest_data={"entries": {"input": {"type": kind, "src": source}}},
    )
    try:
        target = "input" if kind == "local_file" else "input/notes.txt"
        assert prepared.imported[target].source == home / "notes.txt"
        assert (home / "notes.txt") in checked
        assert (prepared.staging / target).read_text() == "home input"
    finally:
        prepared.cleanup()


@pytest.mark.asyncio
async def test_cancellation_during_input_authorization_cleans_staging(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    entered = asyncio.Event()

    async def authorize(_path):
        entered.set()
        await asyncio.Event().wait()

    staging = tmp_path / "inputs"
    task = asyncio.create_task(
        prepare_manifest(
            origin=origin,
            staging_parent=staging,
            authorize_read=authorize,
        )
    )
    await asyncio.wait_for(entered.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert list(staging.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["bytes", "staging", "entries"])
async def test_manifest_limits_bound_all_roots_and_remove_incomplete_staging(tmp_path, limit):
    origin = tmp_path / "project"
    origin.mkdir()
    (origin / "a.txt").write_bytes(b"1234")
    other = tmp_path / "other.txt"
    other.write_bytes(b"5678")
    staging = tmp_path / "inputs"

    async def authorize(_path):
        pass

    limits = InputLimits(
        max_bytes=7 if limit == "bytes" else 100,
        staging_bytes=7 if limit == "staging" else 100,
        max_entries=2 if limit == "entries" else 100,
    )
    with pytest.raises(ValueError, match="exceeds"):
        await prepare_manifest(
            origin=origin,
            staging_parent=staging,
            authorize_read=authorize,
            manifest_data={"entries": {"extra": {"type": "local_file", "src": str(other)}}},
            input_limits=limits,
        )
    assert list(staging.iterdir()) == []
    assert (origin / "a.txt").read_bytes() == b"1234" and other.read_bytes() == b"5678"


@pytest.mark.asyncio
async def test_manifest_counts_inline_and_copied_inputs_and_bounds_excluded_scan(tmp_path):
    origin = tmp_path / "project"
    origin.mkdir()
    (origin / "a.txt").write_bytes(b"1234")

    async def authorize(_path):
        pass

    prepared = await prepare_manifest(
        origin=origin,
        staging_parent=tmp_path / "inputs",
        authorize_read=authorize,
        manifest_data={"entries": {"inline": {"type": "file", "content": b"abc"}}},
        input_limits=InputLimits(max_bytes=7, staging_bytes=4, max_entries=3),
    )
    try:
        assert prepared.input_summary_known
        assert (prepared.input_bytes, prepared.input_files, prepared.input_entries) == (7, 2, 3)
        assert prepared.input_staging_bytes == 4
    finally:
        prepared.cleanup()
    for index in range(5):
        (origin / f"ignored-{index}").touch()
    with pytest.raises(ValueError, match="entry limit"):
        await prepare_manifest(
            origin=origin,
            staging_parent=tmp_path / "inputs",
            authorize_read=authorize,
            excludes=("*",),
            input_limits=InputLimits(max_entries=3),
        )
    assert list((tmp_path / "inputs").iterdir()) == []


@pytest.mark.asyncio
async def test_manifest_input_deadline_cancels_wait_and_cleans_owned_staging(tmp_path):
    origin = tmp_path / "project"
    origin.mkdir()

    async def authorize(_path):
        await asyncio.Event().wait()

    with pytest.raises(TimeoutError):
        await prepare_manifest(
            origin=origin,
            staging_parent=tmp_path / "inputs",
            authorize_read=authorize,
            input_limits=InputLimits(timeout_seconds=0.02),
        )
    assert list((tmp_path / "inputs").iterdir()) == []


@pytest.mark.asyncio
async def test_deadline_during_chunked_copy_joins_worker_and_removes_partial_file(
    tmp_path, monkeypatch
):
    import time
    from contextlib import contextmanager
    from pathlib import Path

    origin = tmp_path / "project"
    origin.mkdir()
    source = origin / "large.bin"
    content = b"x" * (2 * 1024 * 1024)
    source.write_bytes(content)
    staging = tmp_path / "inputs"
    original_open = Path.open
    copied_before_timeout = []

    @contextmanager
    def slow_reader(*args, **kwargs):
        with original_open(source, *args, **kwargs) as stream:

            class Reader:
                reads = 0

                def read(self, size=-1):
                    self.reads += 1
                    if self.reads == 2:
                        partial = next(staging.glob("sandbox-input-*/repo/large.bin"))
                        copied_before_timeout.append(partial.stat().st_size)
                        time.sleep(0.7)
                    return stream.read(size)

            yield Reader()

    def open_path(path, *args, **kwargs):
        if path == source and args and args[0] == "rb":
            return slow_reader(*args, **kwargs)
        return original_open(path, *args, **kwargs)

    async def authorize(_path):
        pass

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_path)
        with pytest.raises(TimeoutError):
            await prepare_manifest(
                origin=origin,
                staging_parent=staging,
                authorize_read=authorize,
                input_limits=InputLimits(timeout_seconds=0.5),
            )
    assert copied_before_timeout == [1024 * 1024]
    assert list(staging.iterdir()) == []
    assert source.read_bytes() == content
