from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox.sessions import SandboxSessionError
from tests.harness.sandbox.test_sdk_binding import binding as binding


async def new_runtime(binding, *, data_root=None, settings=None):
    if settings is not None:
        binding.settings.write_text(
            json.dumps(
                {
                    "sandbox": {
                        "enabled": True,
                        "backend": "unix-local",
                        "networkAccess": True,
                        **settings,
                    }
                }
            )
        )
    return await ManagedSandbox.from_settings(
        origin=binding.origin,
        history=binding.history,
        allowed_tools=[SimpleNamespace(name=name) for name in binding.runtime.allowed],
        data_root=data_root,
    )


async def invoke(runtime, name, **args):
    tool = next(tool for tool in runtime.tools if tool.name == name)
    return await tool.on_invoke_tool(None, json.dumps(args))


@pytest.mark.asyncio
async def test_closed_workspace_restores_remote_edits_without_reimporting_changed_host(binding):
    runtime = binding.runtime
    await runtime.run_config(checkpoint=1)
    await invoke(runtime, "read_file", path="sample.txt")
    assert (
        await invoke(
            runtime,
            "apply_patch",
            patch=(
                "*** Begin Patch\n*** Update File: sample.txt\n@@\n-before\n+remote edit\n*** End Patch\n"
            ),
        )
        == "Done!"
    )
    await invoke(runtime, "exec_command", cmd="printf artifact > generated.txt")
    original = await runtime.workspace.start()
    root = Path(original.state.manifest.root)
    await runtime.aclose()
    assert not root.exists()
    assert not runtime.prepared.staging.exists()
    (binding.origin / "sample.txt").write_text("new user edit\n")

    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        await resumed.run_config(checkpoint=1)
        assert resumed.files.checkpoint == 2
        assert "remote edit" in await invoke(resumed, "read_file", path="sample.txt")
        assert "artifact" in await invoke(resumed, "read_file", path="generated.txt")
        from koder_agent.harness.sandbox.workspace_io import WorkspaceConflictError

        with pytest.raises(WorkspaceConflictError, match="host file changed"):
            await resumed.export(["sample.txt"])
        assert (binding.origin / "sample.txt").read_text() == "new user edit\n"
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_conversation_reference_selects_workspace_on_next_runtime(binding):
    first = await new_runtime(binding)
    try:
        await first.run_config()
        await invoke(first, "exec_command", cmd="printf remembered > remembered.txt")
    finally:
        await first.aclose()
    resumed = await new_runtime(binding)
    try:
        assert resumed.data_root == first.data_root
        assert "remembered" in await invoke(resumed, "read_file", path="remembered.txt")
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_snapshot_keeps_process_live_and_seeding_copies_the_source(binding):
    runtime = binding.runtime
    await runtime.run_config()
    process = json.loads(
        await invoke(runtime, "exec_command", cmd="cat", tty=True, yield_time_ms=10)
    )
    descriptor = await runtime.snapshot()
    path = Path(descriptor["base_path"]) / f"{descriptor['id']}.tar"
    frozen = path.read_bytes()
    response = json.loads(
        await invoke(
            runtime, "write_stdin", session_id=process["session_id"], chars="still alive\n"
        )
    )
    assert "still alive" in response["output"]
    await runtime.aclose()
    seeded = await new_runtime(
        binding, data_root=runtime.data_root / "seeded", settings={"snapshot": {"path": str(path)}}
    )
    try:
        await seeded.run_config()
        assert "before" in await invoke(seeded, "read_file", path="sample.txt")
        await invoke(seeded, "exec_command", cmd="printf changed > sample.txt")
    finally:
        await seeded.aclose()
    assert path.read_bytes() == frozen


@pytest.mark.asyncio
async def test_unsettled_record_requires_explicit_recovery_and_missing_snapshot_does_not_recreate(
    binding,
):
    runtime = binding.runtime
    await runtime.run_config()
    await runtime.aclose()
    path = runtime.data_root / "state.json"
    payload = json.loads(path.read_text())
    payload["status"] = "active"
    path.write_text(json.dumps(payload))
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        with pytest.raises(SandboxSessionError, match="did not close normally"):
            await resumed.prepare()
        assert resumed.workspace is None
        await resumed.recover()
        assert "before" in await invoke(resumed, "read_file", path="sample.txt")
    finally:
        await resumed.aclose()
    latest = json.loads(path.read_text())
    snapshot = latest["sandbox_state"]["snapshot"]
    (Path(snapshot["base_path"]) / f"{snapshot['id']}.tar").unlink()
    missing = await new_runtime(binding, data_root=runtime.data_root)
    try:
        with pytest.raises(SandboxSessionError, match="snapshot is unavailable"):
            await missing.prepare()
        assert missing.workspace is None
    finally:
        await missing.aclose()


@pytest.mark.asyncio
async def test_cli_snapshot_selection_restores_saved_files_and_fresh_preserves_archives(binding):
    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
    from koder_agent.harness.sandbox.recovery import remembered_workspace
    from koder_agent.harness.session_flow import _SchedulerState

    runtime = await new_runtime(binding)
    scheduler = SimpleNamespace(
        sandbox=runtime,
        session=binding.history,
        tools=[SimpleNamespace(name=name) for name in runtime.allowed],
        permission_service=binding.permissions,
        approver=lambda *args: None,
        reset_agent=AsyncMock(),
    )

    async def approve(*_args):
        return True

    async def close():
        if scheduler.sandbox is not None:
            await scheduler.sandbox.aclose()
            scheduler.sandbox = None

    scheduler.approver = approve
    scheduler.close_sandbox = close
    dispatcher = _SchedulerState(SimpleNamespace(), scheduler)
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    try:
        await runtime.run_config()
        output = await handler._execute_sandbox(scheduler, ["snapshot"])
        assert "Sandbox snapshot saved" in output
        snapshot_id = next(iter(runtime.snapshots))
        descriptor = runtime.snapshots[snapshot_id]["snapshot"]
        path = Path(descriptor["base_path"]) / f"{snapshot_id}.tar"
        frozen = path.read_bytes()
        await invoke(runtime, "exec_command", cmd="printf changed > sample.txt")
        output = await handler._execute_sandbox(dispatcher, ["recover", snapshot_id])
        assert "recovered" in output
        assert "sandbox" not in dispatcher.__dict__
        assert "before" in await invoke(scheduler.sandbox, "read_file", path="sample.txt")
        await close()
        assert path.read_bytes() == frozen
        output = await handler._execute_sandbox(dispatcher, ["fresh"])
        assert "fresh workspace" in output
        assert path.exists()
        assert remembered_workspace(binding.origin, binding.history.session_id) is None
    finally:
        await close()


@pytest.mark.asyncio
async def test_resume_rebuilds_ephemeral_values_from_current_environment(binding, monkeypatch):
    monkeypatch.setenv("KODER_TEST_ROTATING_VALUE", "synthetic-first")
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "ephemeral",
        settings={
            "manifest": {
                "environment": {"value": {"OPAQUE": {"$env": "KODER_TEST_ROTATING_VALUE"}}}
            }
        },
    )
    try:
        await runtime.run_config()
        session = await runtime.workspace.start()
        assert (
            await session.exec('printf "%s" "$OPAQUE"', shell=True)
        ).stdout == b"synthetic-first"
    finally:
        await runtime.aclose()
    monkeypatch.setenv("KODER_TEST_ROTATING_VALUE", "synthetic-second")
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        await resumed.run_config()
        session = await resumed.workspace.start()
        assert (
            await session.exec('printf "%s" "$OPAQUE"', shell=True)
        ).stdout == b"synthetic-second"
    finally:
        await resumed.aclose()
    saved = (runtime.data_root / "state.json").read_text()
    assert "synthetic-first" not in saved
    assert "synthetic-second" not in saved


class MemoryS3:
    def __init__(self, objects):
        self.objects = objects
        self.closed = False

    def upload_fileobj(self, stream, bucket, key):
        self.objects[bucket, key] = stream.read()

    def download_fileobj(self, bucket, key, stream):
        stream.write(self.objects[bucket, key])

    def head_object(self, **kwargs):
        if (kwargs["Bucket"], kwargs["Key"]) not in self.objects:
            from botocore.exceptions import ClientError

            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {}

    def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_cancelled_snapshot_client_creation_closes_late_transport(binding, monkeypatch):
    import boto3

    from koder_agent.harness.sandbox.snapshots import SnapshotStore

    started, release = threading.Event(), threading.Event()
    transport = MemoryS3({})

    def client(*_args, **_kwargs):
        started.set()
        assert release.wait(2)
        return transport

    monkeypatch.setattr(boto3, "Session", lambda **_kwargs: SimpleNamespace(client=client))
    task = asyncio.create_task(
        SnapshotStore.from_config(
            {"type": "s3", "bucket": "synthetic"},
            binding.runtime.data_root,
        )
    )
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert transport.closed
    finally:
        release.set()


@pytest.mark.asyncio
async def test_cancelled_snapshot_source_open_closes_late_file(binding, monkeypatch):
    from koder_agent.harness.sandbox.snapshots import SnapshotStore

    source = binding.origin / "input.tar"
    source.write_bytes(b"synthetic snapshot input")
    store = await SnapshotStore.from_config(None, binding.runtime.data_root)
    started, release = threading.Event(), threading.Event()
    opened = []
    original = Path.open

    def open_file(path, *args, **kwargs):
        stream = original(path, *args, **kwargs)
        if path == source and args == ("rb",):
            opened.append(stream)
            started.set()
            assert release.wait(2)
        return stream

    async def authorize(_path):
        return None

    monkeypatch.setattr(Path, "open", open_file)
    task = asyncio.create_task(
        store.seed(str(source), origin=binding.origin, authorize_read=authorize)
    )
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert opened and opened[0].closed
    finally:
        release.set()
        await store.aclose()


@pytest.mark.asyncio
async def test_snapshot_home_path_authorizes_and_copies_the_expanded_source(tmp_path, monkeypatch):
    from koder_agent.harness.sandbox.snapshots import SnapshotStore

    home = tmp_path / "home"
    home.mkdir()
    source = home / "saved.tar"
    source.write_bytes(b"synthetic snapshot")
    monkeypatch.setenv("HOME", str(home))
    store = await SnapshotStore.from_config(None, tmp_path / "store")
    authorize = AsyncMock()
    try:
        snapshot = await store.seed(
            {"path": "~/saved.tar"}, origin=tmp_path / "project", authorize_read=authorize
        )
        authorize.assert_awaited_once_with(source)
        with await snapshot.restore(dependencies=store.dependencies) as restored:
            assert restored.read() == source.read_bytes()
    finally:
        await store.aclose()


@pytest.mark.asyncio
async def test_real_sdk_remote_snapshot_roundtrip_with_s3_transport_substitute(
    binding, monkeypatch
):
    import boto3

    objects, clients = {}, []

    def client(*_args, **_kwargs):
        transport = MemoryS3(objects)
        clients.append(transport)
        return transport

    monkeypatch.setattr(boto3, "Session", lambda **_kwargs: SimpleNamespace(client=client))
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "remote",
        settings={
            "snapshotStore": {"type": "s3", "bucket": "synthetic-bucket", "prefix": "snapshots"}
        },
    )
    try:
        await runtime.run_config()
        await invoke(runtime, "exec_command", cmd="printf remote-storage > from-s3.txt")
    finally:
        await runtime.aclose()
    assert objects and clients[0].closed
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        assert "remote-storage" in await invoke(resumed, "read_file", path="from-s3.txt")
    finally:
        await resumed.aclose()
    record = json.loads((runtime.data_root / "state.json").read_text())
    source_id = record["sandbox_state"]["snapshot"]["id"]
    source_key = ("synthetic-bucket", f"snapshots/{source_id}.tar")
    frozen = objects[source_key]
    seeded = await new_runtime(
        binding,
        data_root=runtime.data_root / "seeded",
        settings={
            "snapshotStore": {"type": "s3", "bucket": "synthetic-bucket", "prefix": "snapshots"},
            "snapshot": {"id": source_id},
        },
    )
    try:
        assert "remote-storage" in await invoke(seeded, "read_file", path="from-s3.txt")
        await invoke(seeded, "exec_command", cmd="printf updated > from-s3.txt")
    finally:
        await seeded.aclose()
    assert objects[source_key] == frozen
    assert all(client.closed for client in clients)
