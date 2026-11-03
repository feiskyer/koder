"""Bridge copies use real private files and SDK return publication, without an MCP mock claim."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import shutil
import threading
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from mcp.types import CallToolResult, TextContent

from koder_agent.harness.sandbox import file_bridge
from koder_agent.harness.sandbox.artifacts import ArtifactLimits, MCPArtifactStore
from koder_agent.harness.sandbox.config import InputLimits
from koder_agent.harness.sandbox.content import ContentLedger
from koder_agent.harness.sandbox.file_bridge import FileBridgeError, MCPFileBridge
from koder_agent.mcp.file_adapters import FileAdapter, InputField, OutputField, get_file_adapter
from tests.harness.sandbox.test_output_artifacts import PRODUCER
from tests.harness.sandbox.test_output_artifacts import outputs as outputs
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest_asyncio.fixture
async def bridge(outputs, tmp_path):
    env = outputs
    state = {"send": True, "receive": True, "destination": True}
    approvals, materializations = [], []

    async def authorize(operation, details):
        if operation == "send":
            assert not (service.copy_root / details["id"]).exists()
        approvals.append((operation, details))
        return state[operation]

    async def receiver(*args, **kwargs):
        return state["destination"]

    files = env.store.files
    runtime = SimpleNamespace(
        control=env.owner,
        files=files,
        data_root=tmp_path / "bridge-runtime",
        prepared=env.binding.runtime.prepared,
        output_artifacts=lambda: env.store,
    )
    store = MCPArtifactStore(
        files=files,
        owner=env.owner,
        data_root=tmp_path / "mcp-return",
        authorize=receiver,
        input_budget=runtime.prepared.input_budget,
    )

    async def materialize(server, tool, result, **kwargs):
        materializations.append(kwargs["call_id"])
        return await store.materialize(server, tool, result, **kwargs)

    runtime.materialize_mcp_result = materialize
    service = MCPFileBridge(runtime, authorize, ArtifactLimits(ttl_seconds=30))
    try:
        yield SimpleNamespace(
            **{
                **vars(env),
                "bridge": service,
                "runtime": runtime,
                "state": state,
                "approvals": approvals,
                "materializations": materializations,
            }
        )
    finally:
        await service.aclose()
        assert not list((service.data_root / "copies").glob("*"))


def receiver(adapter):
    return {
        "server": "fixture",
        "tool": adapter.tool_name,
        "public_tool": "mcp__fixture__" + adapter.tool_name,
        "config_digest": "a" * 64,
    }


def result(**structured):
    return CallToolResult(
        content=[TextContent(type="text", text="fixture completed")],
        structuredContent=structured or None,
    )


async def prepare(env, adapter=None, *, arguments=None, check=None, source=None):
    adapter = adapter or get_file_adapter("filesystem.write_file.utf8")
    return await env.bridge.prepare(
        adapter,
        receiver=receiver(adapter),
        sources={"file": source or {"path": "sample.txt"}},
        arguments=arguments or {},
        recheck_receiver=check,
    )


async def received_bytes(env, call):
    records = [
        item
        for item in env.runtime.files.content.artifacts
        if item["id"].startswith(call.call_id + ":")
    ]
    session = await env.runtime.files.workspace.start()
    return [
        await session.read_bounded(Path(item["path"]), max_bytes=item["size"] + 1)
        for item in records
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["utf8", "base64", "edit", "move"])
async def test_fixed_adapters_roundtrip_copies_and_keep_original_work(bridge, mode):
    env = bridge
    data = b"name,value\na,1\n" if mode != "move" else b"binary\x00\xff"
    session = await env.runtime.files.workspace.start()
    await session.write(Path("repo/sample.txt"), io.BytesIO(data))
    if mode == "base64":
        adapter = FileAdapter(
            "fixture.base64",
            "transform",
            (InputField("file", ("data",), "base64"),),
            (OutputField("result", result_field=("data",), encoding="base64"),),
        )
    else:
        adapter = get_file_adapter(
            {
                "utf8": "filesystem.write_file.utf8",
                "edit": "filesystem.edit_file",
                "move": "filesystem.move_file",
            }[mode]
        )
    call = await prepare(env, adapter)
    planned = deepcopy(call.arguments)
    assert call._area is None and not list(env.bridge.copy_root.iterdir())
    await env.bridge.before_send(call)
    assert call.arguments == planned
    assert env.approvals[0][0] == "send"
    assert env.approvals[0][1]["receiver"] == receiver(adapter)
    assert env.approvals[0][1]["sources"]["file"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert call.record["call_outcome"] == "unknown"
    if mode == "base64":
        raw = base64.b64decode(call.arguments["data"], validate=True)
        expected = raw + b"b,2\n" * (ArtifactLimits().inline_chars // 4 + 5)
        raw_result = result(data=base64.b64encode(expected).decode())
    elif mode == "utf8":
        expected = data
        Path(call.arguments["path"]).write_text(call.arguments["content"])
        raw_result = result()
    elif mode == "edit":
        assert Path(call.arguments["path"]).read_bytes() == data
        expected = data.replace(b"a,1", b"a,2")
        Path(call.arguments["path"]).write_bytes(expected)
        raw_result = result()
    else:
        expected = data
        os.rename(call.arguments["source"], call.arguments["destination"])
        raw_result = result()
    response = await env.bridge.complete(call, raw_result)
    assert response.content and await received_bytes(env, call) == [expected]
    assert call.record["call_outcome"] == "success"
    assert call.record["return_transfer_outcome"] == "complete"
    assert call.record["cleanup_outcome"] == "complete"
    assert not call._area.root.exists()
    assert await session.read_bounded(Path("repo/sample.txt"), max_bytes=100) == data
    assert (env.binding.origin / "sample.txt").read_bytes() == b"before\n"
    assert not env.runtime.files.content.exports
    assert all(item["save_status"] == "unsaved" for item in env.runtime.files.content.outputs)
    saved = env.runtime.files.content.state()
    recovered = ContentLedger(
        env.runtime.files.prepared, owner=env.runtime.files.content.owner, state=saved
    )
    assert recovered.bridge_calls == env.runtime.files.content.bridge_calls


@pytest.mark.asyncio
async def test_artifact_reference_uses_its_frozen_version_after_workspace_edit(bridge):
    env = bridge
    frozen = await env.store.capture("sample.txt", producer=PRODUCER)
    session = await env.runtime.files.workspace.start()
    await session.write(Path("repo/sample.txt"), io.BytesIO(b"new workspace version"))
    call = await prepare(env, source={"artifact_id": frozen["id"]})
    await env.bridge.before_send(call)
    assert call.arguments["content"] == "before\n"
    Path(call.arguments["path"]).write_text(call.arguments["content"])
    await env.bridge.complete(call, result())
    assert await received_bytes(env, call) == [b"before\n"]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["receiver", "owner", "expired", "arguments", "copy", "denied"])
async def test_send_rechecks_exact_binding_before_any_host_call(bridge, change, monkeypatch):
    env = bridge
    valid = True
    call = await prepare(env, get_file_adapter("filesystem.move_file"), check=lambda: valid)
    identity = env.owner.identity
    if change == "receiver":
        valid = False
    elif change == "owner":
        env.owner.identity = replace(identity, generation="different")
    elif change == "expired":
        call.record["expires_at"] = time.time() - 1
    elif change == "arguments":
        call.arguments["source"] = str(env.binding.origin / "sample.txt")
    elif change == "denied":
        env.state["send"] = False
    else:
        write = file_bridge._CopyArea.write

        def corrupt(area, folder, name, data, writable):
            write(area, folder, name, data, writable)
            Path(area.path(folder, name)).write_bytes(b"changed copy")

        monkeypatch.setattr(file_bridge._CopyArea, "write", corrupt)
    try:
        with pytest.raises(PermissionError):
            await env.bridge.before_send(call)
        assert call.record["call_outcome"] == "not_started"
        assert not env.materializations
        assert not list(env.bridge.copy_root.iterdir())
    finally:
        env.owner.identity = identity


@pytest.mark.asyncio
async def test_return_can_be_authorized_later_without_calling_the_host_again(bridge):
    env = bridge
    call = await prepare(env)
    await env.bridge.before_send(call)
    Path(call.arguments["path"]).write_text("completed result")
    env.state["destination"] = False
    denied = await env.bridge.complete(call, result())
    assert call.record["return_transfer_outcome"] == "blocked"
    assert call.call_id in denied.content[0].text
    assert not env.runtime.files.content.artifacts and not call._area.root.exists()
    # Rebuild from the actual persisted JSON, not a shared in-memory ledger.
    saved = json.loads((env.binding.runtime.data_root / "state.json").read_text())
    files = env.runtime.files
    files.content = ContentLedger(files.prepared, owner=files.content.owner, state=saved["content"])
    env.runtime.prepared.input_budget.restore(saved["input_summary"])
    resumed = MCPFileBridge(env.runtime, env.bridge.authorize, env.bridge.limits)
    env.state["destination"] = True
    await resumed.receive(call.call_id)
    assert await received_bytes(env, call) == [b"completed result"]
    charged = deepcopy(env.runtime.prepared.input_budget.summary())
    count = len(env.materializations)
    shutil.rmtree(resumed._result_directory(call.call_id))
    receipt = await resumed.receive(call.call_id)
    assert len(env.materializations) == count
    assert env.runtime.prepared.input_budget.summary() == charged
    assert "already saved" in receipt.content[0].text
    assert "fixture completed" not in receipt.content[0].text
    assert files.content.bridge_calls[-1]["return_transfer_outcome"] == "complete"
    assert call.record["return_transfer_outcome"] == "blocked"


@pytest.mark.asyncio
async def test_unknown_receive_ids_do_not_allocate_locks(bridge):
    for identifier in ("invalid", "0" * 32):
        with pytest.raises(KeyError):
            await bridge.bridge.receive(identifier)
    assert not bridge.bridge._receive_locks


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled_file", ["result.json", "part-0"])
async def test_cancelled_cache_write_keeps_persisted_capacity(bridge, monkeypatch, cancelled_file):
    env = bridge
    call = await prepare(env)
    await env.bridge.before_send(call)
    Path(call.arguments["path"]).write_bytes(b"retained bytes")
    written, release = threading.Event(), threading.Event()
    stage = file_bridge._stage_candidate

    def delayed_stage(path, data):
        stage(path, data)
        if Path(path).name == cancelled_file:
            written.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release the completed cache write")

    monkeypatch.setattr(file_bridge, "_stage_candidate", delayed_stage)
    pending = asyncio.create_task(env.bridge.complete(call, result()))
    try:
        assert await asyncio.to_thread(written.wait, 3)
        pending.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
    finally:
        release.set()
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
    saved = json.loads((env.binding.runtime.data_root / "state.json").read_text())["content"]
    restored = ContentLedger(
        env.runtime.files.prepared, owner=env.runtime.files.content.owner, state=saved
    )
    record = restored.bridge_calls[-1]
    directory = env.bridge._result_directory(call.call_id)
    physical = sum(path.stat().st_size for path in directory.iterdir() if path.is_file())
    accounted = (record["result"] or {}).get("size", 0) + sum(
        item["size"] for item in record["outputs"]
    )
    assert (directory / cancelled_file).is_file()
    assert physical <= accounted
    assert record["call_outcome"] == "success" and record["return_transfer_outcome"] == "unknown"
    monkeypatch.setattr(
        file_bridge,
        "MAX_ARTIFACT_BYTES",
        accounted + sum(item["size"] for item in record["sources"].values()),
    )
    with pytest.raises(FileBridgeError, match="byte limit"):
        await prepare(env)
    env.runtime.files.content = restored
    resumed = MCPFileBridge(env.runtime, env.bridge.authorize, env.bridge.limits)
    with pytest.raises(FileBridgeError, match="unconfirmed"):
        await resumed.receive(call.call_id)
    assert not env.materializations


@pytest.mark.asyncio
async def test_budget_denial_retains_result_without_starting_return_io(bridge):
    env = bridge
    call = await prepare(env)
    await env.bridge.before_send(call)
    Path(call.arguments["path"]).write_bytes(b"retained result")
    budget = env.runtime.prepared.input_budget
    budget.limits = InputLimits(max_bytes=max(1, budget.bytes), max_file_bytes=32)
    before = deepcopy(budget.summary())
    response = await env.bridge.complete(call, result())
    assert "budget" in response.content[0].text
    assert call.record["return_transfer_outcome"] == "blocked"
    assert call.record["result"] is not None
    assert not env.materializations and budget.summary() == before


@pytest.mark.asyncio
async def test_lost_return_acknowledgement_is_unknown_and_never_replayed(bridge):
    env = bridge
    call = await prepare(env)
    await env.bridge.before_send(call)
    Path(call.arguments["path"]).write_bytes(b"delivered before lost acknowledgement")
    materialize = env.runtime.materialize_mcp_result

    async def lose_ack(*args, **kwargs):
        await materialize(*args, **kwargs)
        raise ConnectionError("return acknowledgement lost")

    env.runtime.materialize_mcp_result = lose_ack
    with pytest.raises(ConnectionError) as failure:
        await env.bridge.complete(call, result())
    assert failure.value.unsafe_to_replay
    assert call.record["call_outcome"] == "success"
    assert call.record["return_transfer_outcome"] == "unknown"
    assert await received_bytes(env, call) == [b"delivered before lost acknowledgement"]
    before = deepcopy(env.runtime.prepared.input_budget.summary())
    with pytest.raises(FileBridgeError, match="unconfirmed"):
        await env.bridge.receive(call.call_id)
    assert len(env.materializations) == 1 and env.runtime.prepared.input_budget.summary() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("attack", ["symlink", "parent", "hardlink"])
async def test_return_reads_only_pinned_regular_private_files(bridge, attack):
    env = bridge
    call = await prepare(env)
    await env.bridge.before_send(call)
    target = Path(call.arguments["path"])
    private = env.binding.origin / "result"
    private.write_bytes(b"not a returned file")
    if attack == "symlink":
        target.symlink_to(private)
    elif attack == "hardlink":
        os.link(private, target)
    else:
        target.parent.rename(target.parent.with_name("original-output"))
        target.parent.symlink_to(env.binding.origin, target_is_directory=True)
    with pytest.raises((OSError, FileBridgeError)):
        await env.bridge.complete(call, result())
    assert not env.materializations and not env.runtime.files.content.artifacts
    assert private.read_bytes() == b"not a returned file"
    assert call.record["call_outcome"] == "success"
    assert call.record["return_transfer_outcome"] == "unknown"
    assert call.record["cleanup_outcome"] == "complete"


@pytest.mark.asyncio
async def test_frozen_return_still_rejects_another_generation_or_expiry(bridge, monkeypatch):
    env = bridge
    call = await prepare(env)
    await env.bridge.before_send(call)
    Path(call.arguments["path"]).write_text("saved response")
    env.state["receive"] = False
    await env.bridge.complete(call, result())
    saved = json.loads((env.binding.runtime.data_root / "state.json").read_text())["content"]
    files = env.runtime.files
    files.content = ContentLedger(files.prepared, owner=files.content.owner, state=saved)
    resumed = MCPFileBridge(env.runtime, env.bridge.authorize, env.bridge.limits)
    identity = env.owner.identity
    env.owner.identity = replace(identity, generation="different")
    try:
        with pytest.raises(PermissionError, match="another owner"):
            await resumed.receive(call.call_id)
    finally:
        env.owner.identity = identity
    expiry = files.content.bridge_calls[-1]["expires_at"]
    with monkeypatch.context() as patch:
        patch.setattr(file_bridge.time, "time", lambda: expiry + 1)
        with pytest.raises(PermissionError, match="expired"):
            await resumed.receive(call.call_id)
    assert not env.materializations


@pytest.mark.asyncio
async def test_oversized_successful_response_preserves_call_fact_and_cleans_copies(bridge):
    env = bridge
    env.bridge.limits = ArtifactLimits(max_file_bytes=64, max_batch_bytes=128)
    call = await prepare(env)
    await env.bridge.before_send(call)
    with pytest.raises(FileBridgeError, match="raw result"):
        await env.bridge.complete(call, result(data="x" * 200))
    assert call.record["call_outcome"] == "success"
    assert call.record["return_transfer_outcome"] == "unknown"
    assert call.record["cleanup_outcome"] == "complete"
    assert call.record["result"] is None and not call._area.root.exists()
    assert not env.materializations


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["symlink", "file"])
async def test_copy_root_initializes_without_records_and_rejects_non_directories(
    bridge, replacement
):
    env = bridge
    copy_root = await env.bridge.initialize()
    assert copy_root.stat().st_mode & 0o777 == 0o700
    assert await env.bridge.initialize() == copy_root
    assert not env.runtime.files.content.bridge_calls
    copy_root.rmdir()
    if replacement == "symlink":
        copy_root.symlink_to(env.binding.origin, target_is_directory=True)
    else:
        copy_root.write_text("not a directory")
    try:
        with pytest.raises(FileBridgeError, match="private directory"):
            await env.bridge.initialize()
        assert not env.runtime.files.content.bridge_calls
    finally:
        copy_root.unlink()


@pytest.mark.asyncio
async def test_failed_call_cleans_private_copies_even_when_receipt_save_fails(bridge, monkeypatch):
    env = bridge
    call = await prepare(env)
    await env.bridge.before_send(call)

    async def fail_save():
        raise OSError("bridge receipt save failed")

    with monkeypatch.context() as patch:
        patch.setattr(env.runtime.files, "persist", fail_save)
        with pytest.raises(OSError, match="receipt save failed"):
            await env.bridge.fail(call, ConnectionError("host result unknown"))
    assert call.record["call_outcome"] == "unknown"
    assert call.record["return_transfer_outcome"] == "unknown"
    assert call.record["cleanup_outcome"] == "complete"
    assert not call._area.root.exists() and not env.bridge._calls
    assert not env.materializations


@pytest.mark.asyncio
async def test_close_attempts_all_owned_copies_after_one_cleanup_failure(bridge, monkeypatch):
    env = bridge
    first, second = await prepare(env), await prepare(env)
    for call in (first, second):
        await env.bridge.before_send(call)

    def reject_first():
        raise OSError("first owned copy cannot be removed")

    with monkeypatch.context() as patch:
        patch.setattr(first._area, "cleanup", reject_first)
        with pytest.raises(OSError, match="first owned copy"):
            await env.bridge.aclose()
    assert first.record["cleanup_outcome"] == "unknown" and first._area.root.exists()
    assert second.record["cleanup_outcome"] == "complete" and not second._area.root.exists()
    assert set(env.bridge._calls) == {first.call_id}
    await env.bridge.aclose()
    assert not env.bridge._calls


@pytest.mark.asyncio
async def test_concurrent_results_reserve_shared_capacity_before_cache_writes(bridge, monkeypatch):
    env = bridge
    monkeypatch.setattr(file_bridge, "MAX_ARTIFACT_BYTES", 1000)
    first, second = await prepare(env), await prepare(env)
    for call in (first, second):
        await env.bridge.before_send(call)
        Path(call.arguments["path"]).write_bytes(b"x" * 700)
    started, release = asyncio.Event(), asyncio.Event()
    execute = file_bridge.run_sync_owned

    async def delayed_write(function, *args, **kwargs):
        if (
            function is file_bridge._stage_candidate
            and Path(args[0]) == env.bridge._result_directory(first.call_id) / "part-0"
        ):
            started.set()
            await release.wait()
        return await execute(function, *args, **kwargs)

    monkeypatch.setattr(file_bridge, "run_sync_owned", delayed_write)
    first_task = asyncio.create_task(env.bridge.complete(first, result()))
    await asyncio.wait_for(started.wait(), timeout=3)
    second_task = asyncio.create_task(env.bridge.complete(second, result()))
    try:
        await asyncio.wait({second_task}, timeout=0.05)
    finally:
        release.set()
    outcomes = await asyncio.gather(first_task, second_task, return_exceptions=True)
    assert isinstance(outcomes[0], CallToolResult)
    assert isinstance(outcomes[1], FileBridgeError)
    assert "retained content" in str(outcomes[1])
    assert second.record["call_outcome"] == "success"
    assert second.record["return_transfer_outcome"] == "unknown"
    restored = ContentLedger(
        env.runtime.files.prepared,
        owner=env.runtime.files.content.owner,
        state=env.runtime.files.content.state(),
    )
    assert restored.bridge_calls == env.runtime.files.content.bridge_calls
    assert not (env.bridge._result_directory(second.call_id) / "part-0").exists()


@pytest.mark.asyncio
async def test_unowned_planned_copy_directory_is_never_removed(bridge):
    env = bridge
    call = await prepare(env, get_file_adapter("filesystem.move_file"))
    planned = env.bridge.copy_root / call.call_id
    planned.mkdir()
    sentinel = planned / "unowned.txt"
    sentinel.write_text("leave this directory alone")

    async def approve(operation, details):
        return True

    env.bridge.authorize = approve
    try:
        with pytest.raises(FileExistsError):
            await env.bridge.before_send(call)
        assert sentinel.read_text() == "leave this directory alone"
        assert call.record["call_outcome"] == "not_started"
        assert call.record["cleanup_outcome"] == "complete"
        assert not env.materializations
    finally:
        sentinel.unlink()
        planned.rmdir()


@pytest.mark.asyncio
async def test_target_denied_during_send_approval_never_exposes_a_copy(bridge):
    env = bridge
    call = await prepare(env, get_file_adapter("filesystem.move_file"))
    events = []

    async def approve(operation, details):
        assert operation == "send"
        assert not list(env.bridge.copy_root.iterdir())
        events.append("approved")
        return True

    async def recheck_target():
        assert events == ["approved"]
        events.append("target-denied")
        raise PermissionError("target policy changed while approval was pending")

    env.bridge.authorize = approve
    with pytest.raises(PermissionError, match="target policy changed"):
        await env.bridge.before_send(call, recheck_target=recheck_target)
    assert events == ["approved", "target-denied"]
    assert call._area is None
    assert not list(env.bridge.copy_root.iterdir())
    assert call.record["call_outcome"] == "not_started"
    assert call.record["cleanup_outcome"] == "complete"
    assert not env.materializations
