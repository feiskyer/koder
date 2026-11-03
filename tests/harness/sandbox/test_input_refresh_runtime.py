"""A runtime refresh closes admission before changing actual SDK files."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from koder_agent.harness.sandbox.control import ControlDeniedError, Phase
from koder_agent.harness.sandbox.input_refresh import InputRefresh
from koder_agent.tools.permission_context import (
    get_tool_permission_context,
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest_asyncio.fixture
async def runtime_refresh(refresh):
    runtime = refresh.binding.runtime
    old = runtime.control, runtime.execution_plan, runtime.backend_control
    runtime.control = refresh.owner
    runtime.execution_plan = refresh.owner.plan
    observed = []
    old_admission = refresh.owner.capture()

    async def seal(workspace):
        assert workspace is runtime.workspace
        assert runtime.control.phase == Phase.SEALING
        with pytest.raises(ControlDeniedError):
            runtime.control.recheck(old_admission)
        observed.append("quiesced")

    runtime.backend_control = SimpleNamespace(seal=seal)
    context = get_tool_permission_context()

    async def approve(tool, args, decision):
        if tool == "sandbox_input_refresh":
            assert observed and observed[-1] == "quiesced"
            assert runtime.control.phase == Phase.SEALING
        return True

    token = set_tool_permission_context(context.permission_service, approver=approve)
    try:
        yield runtime, observed
    finally:
        reset_tool_permission_context(token)
        runtime.control, runtime.execution_plan, runtime.backend_control = old


@pytest.mark.asyncio
async def test_runtime_quiesces_before_input_and_reopens_same_plan(runtime_refresh):
    runtime, observed = runtime_refresh
    before = runtime.control.serialize()
    (runtime.origin / "sample.txt").write_text("fresh host")
    batch = await runtime.refresh_inputs(["sample.txt"])
    assert observed == ["quiesced"]
    assert batch["items"][0]["status"] == "applied"
    session = await runtime.workspace.start()
    assert await session.read_bounded(Path("repo/sample.txt"), max_bytes=20) == b"fresh host"
    assert runtime.control.model_allowed
    assert runtime.control.epoch == before["epoch"] + 1
    assert runtime.control.absolute_expires_at == before["absolute_expires_at"]
    saved = json.loads((runtime.data_root / "state.json").read_text())
    assert saved["content"]["refreshes"][0]["id"] == batch["id"]


@pytest.mark.asyncio
async def test_busy_workspace_does_not_start_quiescence(runtime_refresh):
    runtime, observed = runtime_refresh
    epoch = runtime.control.epoch
    async with runtime.control.activity(command=True):
        with pytest.raises(RuntimeError, match="active or paused"):
            await runtime.refresh_inputs(["sample.txt"])
    assert observed == []
    assert runtime.control.epoch == epoch
    assert runtime.files.content.refreshes == []


@pytest.mark.asyncio
async def test_refused_recipient_keeps_unprocessed_selection_and_reopens(runtime_refresh):
    runtime, _ = runtime_refresh
    (runtime.origin / "sample.txt").write_text("refused host")
    runtime._authorize_input_transfer = AsyncMock(return_value=False)
    with pytest.raises(PermissionError, match="not authorized"):
        await runtime.refresh_inputs(["sample.txt"])
    assert runtime.control.model_allowed
    session = await runtime.workspace.start()
    assert await session.read_bounded(Path("repo/sample.txt"), max_bytes=20) == b"before\n"
    assert runtime.files.content.refreshes[0]["items"] == []
    assert runtime.files.content.refreshes[0]["unprepared"] == ["repo/sample.txt"]


@pytest.mark.asyncio
async def test_consumer_warmup_has_transport_admission_but_no_model_admission(runtime_refresh):
    runtime, _ = runtime_refresh

    async def warmup():
        runtime.control.capture()
        with pytest.raises(ControlDeniedError, match="not ready"):
            runtime.control.require_model()

    runtime._prepare_phase_access = warmup
    await runtime.refresh_inputs(["sample.txt"])
    assert runtime.control.model_allowed


@pytest.mark.asyncio
async def test_reconcile_locked_unknown_write_does_not_publish_again(runtime_refresh, monkeypatch):
    runtime, _ = runtime_refresh
    original = InputRefresh._publish
    published = []

    async def lost_response(service, *args):
        await original(service, *args)
        published.append(True)
        raise OSError("synthetic response lost after write")

    (runtime.origin / "sample.txt").write_text("already published")
    monkeypatch.setattr(InputRefresh, "_publish", lost_response)
    with pytest.raises(OSError, match="response lost"):
        await runtime.refresh_inputs(["sample.txt"])
    batch = runtime.files.content.refreshes[-1]
    assert batch["items"][0]["status"] == "unknown"
    assert runtime.control.phase == Phase.LOCKED
    result = await runtime.refresh_inputs(batch_id=batch["id"], reconcile=True)
    assert result["items"][0]["status"] == "applied"
    assert published == [True]
    assert runtime.control.model_allowed


@pytest.mark.asyncio
async def test_reconciling_old_batch_cannot_unlock_another_unknown_batch(
    runtime_refresh, monkeypatch
):
    runtime, _ = runtime_refresh
    (runtime.origin / "sample.txt").write_text("first")
    first = await runtime.refresh_inputs(["sample.txt"])
    original = InputRefresh._publish
    writes = []

    async def lose_response(service, *args):
        await original(service, *args)
        writes.append(True)
        raise OSError("lost response")

    monkeypatch.setattr(InputRefresh, "_publish", lose_response)
    (runtime.origin / "sample.txt").write_text("second")
    with pytest.raises(OSError):
        await runtime.refresh_inputs(["sample.txt"])
    second = runtime.files.content.refreshes[-1]
    with pytest.raises(RuntimeError, match="unconfirmed writes"):
        await runtime.refresh_inputs(batch_id=first["id"], reconcile=True)
    assert second["items"][0]["status"] == "unknown"
    assert runtime.control.phase == Phase.LOCKED
    assert writes == [True]
    await runtime.refresh_inputs(batch_id=second["id"], reconcile=True)
    assert runtime.control.model_allowed
    assert writes == [True]
