"""Saved catalogs transfer real bytes without retaining their source compute."""

from __future__ import annotations

import asyncio
import gc
import io
import json
import threading
import time
import uuid
from contextvars import copy_context
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.sandbox import artifact_catalog
from koder_agent.harness.sandbox.artifact_catalog import ArtifactCatalogError
from koder_agent.harness.sandbox.artifacts import ArtifactLimits
from koder_agent.harness.sandbox.config import InputLimits
from koder_agent.harness.sandbox.control import WorkspaceControl
from koder_agent.harness.sandbox.output_artifacts import OutputArtifactError
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox.sessions import SandboxWorkspace
from koder_agent.tools.permission_context import (
    enforce_tool_permission,
    get_tool_permission_context,
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_artifact_catalog import (
    PAYLOAD,
    alter_state,
    catalog,
)
from tests.harness.sandbox.test_artifact_catalog import (
    archived as archived,
)
from tests.harness.sandbox.test_output_artifacts import (
    RECEIVER,
)
from tests.harness.sandbox.test_output_artifacts import (
    outputs as outputs,
)
from tests.harness.sandbox.test_output_artifacts import (
    receiving as receiving,
)
from tests.harness.sandbox.test_sdk_binding import binding as binding


def source_scope():
    token = set_tool_permission_context(None, denied_tools={"run_shell": "source scope"})
    try:
        return copy_context(), get_tool_permission_context()
    finally:
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_released_source_transfers_once_with_current_separate_scopes(
    archived, receiving, monkeypatch
):
    async with asyncio.timeout(3):
        while archived.runtime_ref() is not None or archived.owner_ref() is not None:
            gc.collect()
            await asyncio.sleep(0.01)
    session = await receiving.runtime.workspace.start()

    def forbidden(*args, **kwargs):
        raise AssertionError("catalog must not recreate source compute or control")

    monkeypatch.setattr(WorkspaceControl, "__init__", forbidden)
    monkeypatch.setattr(ManagedSandbox, "from_settings", AsyncMock(side_effect=forbidden))
    monkeypatch.setattr(SandboxWorkspace, "start", AsyncMock(side_effect=forbidden))
    monkeypatch.setattr(receiving.runtime.workspace, "start", AsyncMock(return_value=session))
    context, scope = source_scope()
    receiver_scope = get_tool_permission_context()
    calls = []

    async def authorize(operation, details):
        assert get_tool_permission_context() is scope
        assert details["source_path"] == str(archived.origin / "report.bin")
        calls.append((operation, details))
        return (
            await enforce_tool_permission("read_file", json.dumps({"path": details["source_path"]}))
            is None
        )

    async def receive(operation, details):
        assert get_tool_permission_context() is receiver_scope
        assert operation == "receive" and details["receiver"] == RECEIVER
        return True

    receiving.store.authorize = receive
    expiry = time.time() + 60
    alter_state(archived, lambda state: state["content"]["outputs"][0].update(expires_at=expiry))
    current = await catalog(archived, authorize=authorize)
    before_state = (archived.data_root / "state.json").read_bytes()
    budget = receiving.runtime.prepared.input_budget
    before = budget.summary()
    identifier = uuid.uuid4().hex
    receipt = await current.transfer_to(
        archived.record["id"],
        receiving.store,
        receiver=RECEIVER,
        transfer_id=identifier,
        source_context=context,
        generation=archived.record["identity"]["generation"],
    )
    assert receipt["status"] == "complete"
    assert receipt["source"] == {
        "id": archived.record["id"],
        "identity": archived.record["identity"],
    }
    assert receipt["expires_at"] == expiry
    assert receipt["path"] == f"inputs/artifacts/{identifier}/payload"
    assert await session.read_bounded(Path(receipt["path"]), max_bytes=100) == PAYLOAD
    assert (receiving.runtime.origin / "keep.txt").read_text() == "receiver original"
    assert budget.bytes == before["bytes"] + len(PAYLOAD)
    assert budget.staging_bytes == before["staging_bytes"] + len(PAYLOAD)
    assert budget.files == before["files"] + 1
    assert budget.entries == before["entries"] + 2
    charged = budget.summary()
    assert (
        await current.transfer_to(
            archived.record["id"],
            receiving.store,
            receiver=RECEIVER,
            transfer_id=identifier,
            source_context=context,
        )
        == receipt
    )
    assert budget.summary() == charged
    assert [name for name, _ in calls] == [
        "transfer",
        "read_saved",
        "validate",
        "validate",
        "transfer",
    ]
    assert calls[0][1]["source"] == receipt["source"]
    assert calls[0][1]["path"] == receipt["path"]
    scope.denied_tools["read_file"] = "source read permission revoked"
    with pytest.raises(PermissionError, match="transfer was not authorized"):
        await current.transfer_to(
            archived.record["id"],
            receiving.store,
            receiver=RECEIVER,
            transfer_id=identifier,
            source_context=context,
        )
    assert budget.summary() == charged
    assert (archived.data_root / "state.json").read_bytes() == before_state


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["missing", "corrupt"])
async def test_saved_bytes_are_verified_before_receiver_publication(archived, receiving, damage):
    current = await catalog(archived)
    saved = archived.data_root / "output-artifacts" / "saved" / archived.record["id"]
    if damage == "missing":
        saved.unlink()
    else:
        saved.write_bytes(b"x" * len(PAYLOAD))
    before = receiving.runtime.prepared.input_budget.summary()
    with pytest.raises(OutputArtifactError, match="did not complete") as error:
        await current.transfer_to(archived.record["id"], receiving.store, receiver=RECEIVER)
    assert isinstance(error.value.__cause__, ArtifactCatalogError)
    assert receiving.runtime.prepared.input_budget.summary() == before
    assert receiving.runtime.files.content.output_imports == []


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["expired", "foreign_owner", "unsaved", "generation"])
async def test_invalid_catalog_selection_never_reaches_receiver(archived, receiving, invalid):
    def change(state):
        record = state["content"]["outputs"][0]
        if invalid == "expired":
            record.update(created_at=time.time() - 3, expires_at=time.time() - 1)
        elif invalid == "foreign_owner":
            record["identity"]["session_id"] = "another-session"
        elif invalid == "unsaved":
            record.update(save_status="unsaved", saved_at=None, saved_location=None)

    alter_state(archived, change)
    before = receiving.runtime.prepared.input_budget.summary()
    with pytest.raises((PermissionError, ArtifactCatalogError)):
        current = await catalog(archived)
        await current.transfer_to(
            archived.record["id"],
            receiving.store,
            receiver=RECEIVER,
            generation="wrong-generation" if invalid == "generation" else None,
        )
    assert receiving.approvals == []
    assert receiving.runtime.files.content.output_imports == []
    assert receiving.runtime.prepared.input_budget.summary() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("denied", ["transfer", "read_saved", "receive"])
async def test_source_and_receiver_authorization_are_required(archived, receiving, denied):
    async def authorize(operation, details):
        return operation != denied

    current = await catalog(archived, authorize=authorize)
    receiving.store.authorize = authorize
    before = receiving.runtime.prepared.input_budget.summary()
    expected = OutputArtifactError if denied == "read_saved" else PermissionError
    with pytest.raises(expected):
        await current.transfer_to(archived.record["id"], receiving.store, receiver=RECEIVER)
    assert receiving.runtime.files.content.output_imports == []
    assert receiving.runtime.prepared.input_budget.summary() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["file", "shared_budget"])
async def test_receiver_limits_are_enforced_before_saved_bytes_are_read(
    archived, receiving, monkeypatch, limit
):
    current = await catalog(archived)
    read = AsyncMock(side_effect=AssertionError("over-budget transfer read the saved blob"))
    monkeypatch.setattr(current, "read_saved", read)
    budget = receiving.runtime.prepared.input_budget
    if limit == "file":
        receiving.store.limits = ArtifactLimits(max_file_bytes=len(PAYLOAD) - 1)
    else:
        budget.limits = InputLimits(max_bytes=budget.bytes + len(PAYLOAD) - 1)
    before = budget.summary()
    with pytest.raises(OutputArtifactError):
        await current.transfer_to(archived.record["id"], receiving.store, receiver=RECEIVER)
    read.assert_not_awaited()
    assert budget.summary() == before
    assert receiving.runtime.files.content.output_imports == []


@pytest.mark.asyncio
async def test_reuse_checks_copy_and_rejects_unsettled_receipts(archived, receiving, monkeypatch):
    current = await catalog(archived)
    identifier = uuid.uuid4().hex
    receipt = await current.transfer_to(
        archived.record["id"], receiving.store, receiver=RECEIVER, transfer_id=identifier
    )
    budget = receiving.runtime.prepared.input_budget.summary()
    session = await receiving.runtime.workspace.start()
    await session.write(Path(receipt["path"]), io.BytesIO(b"changed receiver copy"))
    read = AsyncMock(side_effect=AssertionError("reuse must not recopy saved bytes"))
    monkeypatch.setattr(current, "read_saved", read)
    with pytest.raises(OutputArtifactError, match="no longer matches"):
        await current.transfer_to(
            archived.record["id"], receiving.store, receiver=RECEIVER, transfer_id=identifier
        )
    receiving.runtime.files.content.output_imports[0]["status"] = "failed"
    with pytest.raises(OutputArtifactError, match="unsettled"):
        await current.transfer_to(
            archived.record["id"], receiving.store, receiver=RECEIVER, transfer_id=identifier
        )
    read.assert_not_awaited()
    assert (
        await session.read_bounded(Path(receipt["path"]), max_bytes=100) == b"changed receiver copy"
    )
    assert receiving.runtime.prepared.input_budget.summary() == budget


@pytest.mark.asyncio
async def test_cancelled_catalog_read_is_joined_before_budget_is_released(
    archived, receiving, monkeypatch
):
    current = await catalog(archived)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    original_read = artifact_catalog._read_saved_bytes

    def blocked_read(*args):
        entered.set()
        try:
            assert release.wait(3)
            return original_read(*args)
        finally:
            finished.set()

    monkeypatch.setattr(artifact_catalog, "_read_saved_bytes", blocked_read)
    budget = receiving.runtime.prepared.input_budget
    before = budget.summary()
    context, _ = source_scope()
    pending = asyncio.create_task(
        current.transfer_to(
            archived.record["id"], receiving.store, receiver=RECEIVER, source_context=context
        )
    )
    try:
        async with asyncio.timeout(3):
            while not entered.is_set():
                await asyncio.sleep(0.01)
        pending.cancel()
        await asyncio.sleep(0.02)
        assert not pending.done()
        assert budget._lock.locked()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
    finally:
        release.set()
        await asyncio.gather(pending, return_exceptions=True)
    assert finished.is_set()
    assert not budget._lock.locked()
    assert budget.summary() == before
    assert receiving.runtime.files.content.output_imports == []


@pytest.mark.asyncio
async def test_current_source_denial_after_staging_prevents_publication(
    archived, receiving, monkeypatch
):
    context, scope = source_scope()
    calls = []

    async def authorize(operation, details):
        assert get_tool_permission_context() is scope
        calls.append(operation)
        if operation == "validate":
            assert details["source"]["id"] == archived.record["id"]
            assert details["source"]["identity"] == archived.record["identity"]
            assert details["source_path"] == str(archived.origin / "report.bin")
            assert "destination" not in details
        return (
            await enforce_tool_permission("read_file", json.dumps({"path": details["source_path"]}))
            is None
        )

    current = await catalog(archived, authorize=authorize)
    session = await receiving.runtime.workspace.start()
    original_write = session.write
    staged = []

    async def revoke_after_write(path, data, **kwargs):
        await original_write(path, data, **kwargs)
        staged.append(await session.read_bounded(path, max_bytes=100))
        scope.denied_tools["read_file"] = "source revoked during receiver staging"

    monkeypatch.setattr(session, "write", revoke_after_write)
    before = receiving.runtime.prepared.input_budget.summary()
    with pytest.raises(OutputArtifactError, match="did not complete"):
        await current.transfer_to(
            archived.record["id"], receiving.store, receiver=RECEIVER, source_context=context
        )
    assert staged == [PAYLOAD]
    assert calls == ["transfer", "read_saved", "validate", "validate"]
    assert receiving.runtime.files.content.output_imports[0]["status"] == "failed"
    assert await session.ls("inputs/artifacts") == []
    assert receiving.runtime.prepared.input_budget.summary() == before


@pytest.mark.asyncio
async def test_source_transfer_denial_before_staging_prevents_target_bytes(
    archived, receiving, monkeypatch
):
    context, scope = source_scope()
    denied = False
    calls = []

    async def authorize(operation, details):
        assert get_tool_permission_context() is scope
        calls.append(operation)
        return operation == "read_saved" or not denied

    async def receive(operation, details):
        nonlocal denied
        assert operation == "receive"
        denied = True
        return True

    current = await catalog(archived, authorize=authorize)
    receiving.store.authorize = receive
    read = AsyncMock(wraps=current.read_saved)
    monkeypatch.setattr(current, "read_saved", read)
    session = await receiving.runtime.workspace.start()
    write = AsyncMock(side_effect=AssertionError("denied source bytes reached target staging"))
    monkeypatch.setattr(session, "write", write)
    identifier = uuid.uuid4().hex
    before = receiving.runtime.prepared.input_budget.summary()
    with pytest.raises(OutputArtifactError, match="did not complete"):
        await current.transfer_to(
            archived.record["id"],
            receiving.store,
            receiver=RECEIVER,
            transfer_id=identifier,
            source_context=context,
        )
    read.assert_awaited_once_with(archived.record["id"], generation=None)
    write.assert_not_awaited()
    assert calls == ["transfer", "read_saved", "validate"]
    for name in (identifier, ".loading-" + identifier):
        path = Path(session.state.manifest.root) / "inputs/artifacts" / name
        assert (await session.exec("test", "!", "-e", str(path), shell=False)).exit_code == 0
    assert receiving.runtime.files.content.output_imports[0]["status"] == "failed"
    assert receiving.runtime.prepared.input_budget.summary() == before
