from __future__ import annotations

import json
from pathlib import Path

import pytest
from agents import Runner
from agents.testing import ScriptedModel, assistant_message, function_call

from koder_agent.harness.sandbox.memory import MemoryGenerationError
from tests.harness.sandbox.test_recovery import new_runtime
from tests.harness.sandbox.test_run_state import patch_provider
from tests.harness.sandbox.test_sdk_binding import binding as binding

ARTIFACTS = json.dumps(
    {
        "rollout_slug": "approval",
        "rollout_summary": "Verified workflow",
        "raw_memory": "Preserve exact approval decisions.",
    }
)
COMMAND = "printf memory-once >> ../memories/effects.txt; cat ../memories/effects.txt"


async def paused_memory(binding, monkeypatch, *, patch=False):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "memory-phase",
        settings={"memory": True, "deferredTools": ["apply_patch" if patch else "exec_command"]},
    )
    main = runtime.agent(
        name="main",
        tools=runtime.tools,
        model=ScriptedModel([[assistant_message("Main completed")]]),
    )
    result = await Runner.run(
        main, "main task", session=binding.history, run_config=await runtime.run_config()
    )
    await runtime.capture_result(result, agent=main)
    path = str(
        Path((await runtime.workspace.start()).state.manifest.root) / "memories/memory_summary.md"
    )
    steps = (
        [
            [function_call("read_file", {"path": path}, call_id="read-summary")],
            [
                function_call(
                    "apply_patch",
                    {
                        "patch": f"*** Begin Patch\n*** Update File: {path}\n@@\n+Approved after restart\n*** End Patch\n"
                    },
                    call_id="memory-patch",
                )
            ],
        ]
        if patch
        else [[function_call("exec_command", {"cmd": COMMAND}, call_id="memory-effect")]]
    )
    extraction = ScriptedModel([[assistant_message(ARTIFACTS)]])
    consolidation = ScriptedModel(steps)
    phases = iter([extraction, consolidation])
    patch_provider(monkeypatch, lambda **_: next(phases))
    history_before = await binding.history.get_items()
    await runtime.aclose()
    assert runtime.memory.status == "paused"
    assert runtime.memory.pending_run is not None
    assert runtime.pending_run is None
    extraction.assert_complete()
    consolidation.assert_complete()
    assert await binding.history.get_items() == history_before
    return runtime, history_before


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_memory_phase_approval_survives_restart_without_reextracting_or_touching_main_history(
    binding, monkeypatch, approved
):
    previous, main_history = await paused_memory(binding, monkeypatch)
    resumed = await new_runtime(binding, data_root=previous.data_root)
    memory = resumed.inspect_memory()
    approval_id = memory.pending_run.data["approvals"][0]["id"]
    await memory.decide(approval_id, approved)
    assert resumed.workspace is None
    assert "/sandbox memory continue" in memory.approvals()
    continuation = ScriptedModel([[assistant_message("Consolidation settled")]])
    models = iter([continuation])
    patch_provider(monkeypatch, lambda **_: next(models))
    try:
        await resumed.prepare()
        approvals_before = len(binding.approvals)
        await memory.generate(resume=True)
        assert memory.status == "generated"
        assert memory.pending_run is None
        actual = await resumed.files._read_bytes("memories/effects.txt")
        assert actual == (b"memory-once" if approved else None)
        assert not any(
            args.get("command") == COMMAND for _, args, _ in binding.approvals[approvals_before:]
        )
        if not approved:
            assert "The user rejected this paused tool call." in str(continuation.last_call.input)
        assert await binding.history.get_items() == main_history
        continuation.assert_complete()
        await resumed.snapshot()
        saved = json.loads((resumed.data_root / "state.json").read_text())
        assert saved["memory_state"]["workflow"] is None
        assert saved["run_state"] is None
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_retrying_selection_write_does_not_rerun_completed_consolidation(
    binding, monkeypatch
):
    from unittest.mock import AsyncMock

    previous, _ = await paused_memory(binding, monkeypatch)
    resumed = await new_runtime(binding, data_root=previous.data_root)
    memory = resumed.inspect_memory()
    await memory.decide(memory.pending_run.data["approvals"][0]["id"], True)
    await resumed.prepare()
    patch_provider(
        monkeypatch, lambda **_: ScriptedModel([[assistant_message("Completed consolidation")]])
    )
    monkeypatch.setattr(
        memory.storage,
        "write_phase_two_selection",
        AsyncMock(side_effect=OSError("fixture storage failure")),
    )
    with pytest.raises(MemoryGenerationError):
        await memory.generate(resume=True)
    assert memory.workflow["consolidated"]
    assert memory.pending_run is None
    await resumed.aclose()
    reopened = await new_runtime(binding, data_root=resumed.data_root)
    try:
        await reopened.prepare()
        phase = AsyncMock(side_effect=AssertionError("completed phase must not run again"))
        monkeypatch.setattr(reopened.memory, "_agent", phase)
        await reopened.memory.generate(retry=True)
        phase.assert_not_awaited()
        assert reopened.memory.status == "generated"
        assert await reopened.files._read_bytes("memories/effects.txt") == b"memory-once"
    finally:
        await reopened.aclose()


@pytest.mark.asyncio
async def test_explicit_file_recovery_discards_memory_phase_authority(binding, monkeypatch):
    previous, _ = await paused_memory(binding, monkeypatch)
    resumed = await new_runtime(binding, data_root=previous.data_root)
    assert resumed.inspect_memory().pending_run is not None
    try:
        await resumed.recover()
        assert resumed.memory.pending_run is None
        assert resumed.memory.workflow is None
        assert resumed.pending_run is None
        saved = json.loads((resumed.data_root / "state.json").read_text())
        assert saved["memory_state"]["workflow"] is None
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_memory_phase_restores_read_evidence_for_deferred_patch(binding, monkeypatch):
    previous, main_history = await paused_memory(binding, monkeypatch, patch=True)
    resumed = await new_runtime(binding, data_root=previous.data_root)
    memory = resumed.inspect_memory()
    await memory.decide(memory.pending_run.data["approvals"][0]["id"], True)
    patch_provider(monkeypatch, lambda **_: ScriptedModel([[assistant_message("Consolidated")]]))
    try:
        await resumed.prepare()
        await memory.generate(resume=True)
        assert (
            await resumed.files._read_bytes("memories/memory_summary.md")
            == b"Approved after restart\n"
        )
        assert await binding.history.get_items() == main_history
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_uncertain_memory_continuation_is_not_replayed_on_close_or_retry(
    binding, monkeypatch
):
    previous, _ = await paused_memory(binding, monkeypatch)
    resumed = await new_runtime(binding, data_root=previous.data_root)
    memory = resumed.inspect_memory()
    await memory.decide(memory.pending_run.data["approvals"][0]["id"], True)
    patch_provider(
        monkeypatch, lambda **_: ScriptedModel([RuntimeError("model failed after tool execution")])
    )
    await resumed.prepare()
    with pytest.raises(MemoryGenerationError):
        await memory.generate(resume=True)
    assert await resumed.files._read_bytes("memories/effects.txt") == b"memory-once"
    assert not memory.pending_run.resumable
    await resumed.aclose()
    reopened = await new_runtime(binding, data_root=resumed.data_root)
    try:
        await reopened.prepare()
        await reopened.memory.generate(retry=True)
        with pytest.raises(MemoryGenerationError, match="did not settle"):
            await reopened.memory.generate(resume=True)
        assert await reopened.files._read_bytes("memories/effects.txt") == b"memory-once"
    finally:
        await reopened.aclose()


@pytest.mark.asyncio
async def test_phase_one_continuation_keeps_newer_rollout_segments_pending(binding, monkeypatch):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "phase-one",
        settings={"memory": True, "deferredTools": ["exec_command"]},
    )
    main = runtime.agent(
        name="main", tools=runtime.tools, model=ScriptedModel([[assistant_message("first")]])
    )
    result = await Runner.run(
        main, "first task", session=binding.history, run_config=await runtime.run_config()
    )
    await runtime.capture_result(result, agent=main)
    patch_provider(
        monkeypatch,
        lambda **_: ScriptedModel(
            [[function_call("exec_command", {"cmd": COMMAND}, call_id="extract-effect")]]
        ),
    )
    await runtime.aclose()
    assert runtime.memory.workflow["phase"]["kind"] == "one"
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        memory = resumed.inspect_memory()
        await memory.decide(memory.pending_run.data["approvals"][0]["id"], True)
        next_main = resumed.agent(
            name="main", tools=resumed.tools, model=ScriptedModel([[assistant_message("second")]])
        )
        result = await Runner.run(
            next_main,
            "new task after memory paused",
            session=binding.history,
            run_config=await resumed.run_config(),
        )
        await resumed.capture_result(result, agent=next_main)
        extraction = ScriptedModel([[assistant_message(ARTIFACTS)]])
        consolidation = ScriptedModel([[assistant_message("Consolidated old segments")]])
        models = iter([extraction, consolidation])
        patch_provider(monkeypatch, lambda **_: next(models))
        await memory.generate(resume=True)
        assert "new task after memory paused" not in str(extraction.first_call.input)
        assert memory.status == "pending"
        assert len(memory.pending) == 1
        assert memory.workflow is None
        assert await resumed.files._read_bytes("memories/effects.txt") == b"memory-once"
        empty = ScriptedModel(
            [
                [
                    assistant_message(
                        json.dumps({"rollout_slug": "", "rollout_summary": "", "raw_memory": ""})
                    )
                ]
            ]
        )
        patch_provider(monkeypatch, lambda **_: empty)
        await memory.generate()
        assert "new task after memory paused" in str(empty.first_call.input)
        assert memory.status == "generated"
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_memory_approvals_leave_a_separate_main_pending_run_unchanged(binding, monkeypatch):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "two-pending",
        settings={"memory": True, "deferredTools": ["exec_command"]},
    )
    main = runtime.agent(
        name="main",
        tools=runtime.tools,
        model=ScriptedModel(
            [[function_call("exec_command", {"cmd": COMMAND}, call_id="memory-effect")]]
        ),
    )
    result = await Runner.run(
        main, "main approval", session=binding.history, run_config=await runtime.run_config()
    )
    await runtime.capture_result(result, agent=main)
    main_pending = json.dumps(runtime.pending_run.data, sort_keys=True)
    main_history = await binding.history.get_items()
    models = iter(
        [
            ScriptedModel([[assistant_message(ARTIFACTS)]]),
            ScriptedModel(
                [[function_call("exec_command", {"cmd": COMMAND}, call_id="memory-effect")]]
            ),
        ]
    )
    patch_provider(monkeypatch, lambda **_: next(models))
    await runtime.aclose()
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        memory = resumed.inspect_memory()
        await memory.decide(memory.pending_run.data["approvals"][0]["id"], True)
        await resumed.prepare()
        patch_provider(
            monkeypatch, lambda **_: ScriptedModel([[assistant_message("Memory settled")]])
        )
        await memory.generate(resume=True)
        assert json.dumps(resumed.pending_run.data, sort_keys=True) == main_pending
        assert await binding.history.get_items() == main_history
        assert await resumed.files._read_bytes("memories/effects.txt") == b"memory-once"
        assert not resumed.pending_run.ready
    finally:
        await resumed.aclose()
