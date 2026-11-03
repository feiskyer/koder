from __future__ import annotations

import json
from pathlib import Path

import pytest
from agents import Runner
from agents.testing import ScriptedModel, assistant_message, function_call

from koder_agent.harness.sandbox.memory import MemoryGenerationError
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from tests.harness.sandbox.test_recovery import new_runtime
from tests.harness.sandbox.test_run_state import patch_provider
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest.mark.asyncio
async def test_memory_reads_summary_from_custom_layout_without_generation(binding):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "memory",
        settings={
            "memory": {
                "generate": None,
                "read": {"live_update": False},
                "layout": {"memories_dir": "research/memory", "sessions_dir": "research/rollouts"},
            },
            "manifest": {
                "entries": {
                    "research/memory": {
                        "type": "dir",
                        "children": {
                            "memory_summary.md": {
                                "type": "file",
                                "content": "Remember the real fixture boundary.",
                            },
                            "MEMORY.md": {"type": "file", "content": "Detailed source evidence"},
                        },
                    }
                }
            },
        },
    )
    try:
        model = ScriptedModel([[assistant_message("read")]])
        agent = runtime.agent(name="memory-reader", model=model, tools=runtime.tools)
        result = await Runner.run(
            agent, "task", session=binding.history, run_config=await runtime.run_config()
        )
        await runtime.capture_result(result, agent=agent)
        instructions = str(model.first_call.system_instructions)
        root = (await runtime.workspace.start()).state.manifest.root
        assert "Remember the real fixture boundary." in instructions
        assert f"{root}/research/memory" in instructions
        assert "Detailed source evidence" not in instructions
        assert runtime.memory.pending == {}
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_generate_only_groups_turns_and_records_failed_runs_without_read_injection(
    binding, monkeypatch
):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "generated",
        settings={"memory": {"read": None}},
    )
    try:
        for turn in range(2):
            agent = runtime.agent(
                name="writer",
                tools=runtime.tools,
                model=ScriptedModel([[assistant_message(f"result {turn}")]]),
            )
            result = await Runner.run(
                agent,
                f"task {turn}",
                session=binding.history,
                run_config=await runtime.run_config(),
            )
            await runtime.capture_result(result, agent=agent)
        await runtime.capture_failure(ValueError("synthetic secret in error"))
        assert await runtime.memory.instructions() == ""
        assert len(runtime.memory.pending) == 1
        filename = next(iter(runtime.memory.pending.values()))
        session = await runtime.workspace.start()
        with await session.read(f"sessions/{filename}") as stream:
            lines = stream.read().decode().splitlines()
        assert len(lines) == 3
        assert json.loads(lines[-1])["terminal_metadata"]["terminal_state"] == "failed"
        assert "synthetic secret in error" not in lines[-1]
        extraction = ScriptedModel(
            [
                [
                    assistant_message(
                        json.dumps({"rollout_slug": "", "rollout_summary": "", "raw_memory": ""})
                    )
                ]
            ]
        )
        patch_provider(monkeypatch, lambda **_: extraction)
        await runtime.aclose()
        extraction.assert_complete()
        assert runtime.memory.status == "generated"
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_generation_failure_preserves_snapshot_and_requires_explicit_retry(
    binding, monkeypatch
):
    root = binding.runtime.data_root / "failed-memory"
    runtime = await new_runtime(binding, data_root=root, settings={"memory": True})
    agent = runtime.agent(
        name="main", tools=runtime.tools, model=ScriptedModel([[assistant_message("result")]])
    )
    result = await Runner.run(
        agent, "task", session=binding.history, run_config=await runtime.run_config()
    )
    await runtime.capture_result(result, agent=agent)
    failure = ScriptedModel([])
    patch_provider(monkeypatch, lambda **_: failure)
    with pytest.raises(MemoryGenerationError):
        await runtime.aclose()
    saved = json.loads((root / "state.json").read_text())
    assert saved["status"] == "closed"
    assert saved["memory_state"]["status"] == "failed"
    assert saved["memory_state"]["pending"]
    resumed = await new_runtime(binding, data_root=root)
    try:
        await resumed.prepare()
        await resumed.memory.generate()
        assert resumed.memory.status == "failed"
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
        await resumed.memory.generate(retry=True)
        assert resumed.memory.status == "generated"
        empty.assert_complete()
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_memory_summary_honors_configured_read_denial(binding):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "denied-memory",
        settings={
            "memory": {"generate": None},
            "denyRead": ["memories"],
            "manifest": {
                "entries": {
                    "memories": {
                        "type": "dir",
                        "children": {
                            "memory_summary.md": {"type": "file", "content": "private summary"}
                        },
                    }
                }
            },
        },
    )
    try:
        await runtime.prepare()
        with pytest.raises(PermissionError, match="denyRead"):
            await runtime.memory.instructions()
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_generation_cannot_read_denied_rollouts_through_internal_storage(
    binding, monkeypatch
):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "private-rollout",
        settings={"memory": True, "denyRead": ["sessions"]},
    )
    agent = runtime.agent(
        name="main", tools=runtime.tools, model=ScriptedModel([[assistant_message("result")]])
    )
    result = await Runner.run(
        agent, "task", session=binding.history, run_config=await runtime.run_config()
    )
    await runtime.capture_result(result, agent=agent)
    from unittest.mock import AsyncMock

    phase = AsyncMock()
    monkeypatch.setattr(runtime.memory, "_agent", phase)
    with pytest.raises(MemoryGenerationError):
        await runtime.aclose()
    phase.assert_not_awaited()
    assert runtime.memory.error == "PermissionError"


@pytest.mark.asyncio
async def test_phase_two_turn_limit_is_effective_and_does_not_mark_selection_success(
    binding, monkeypatch
):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "limited",
        settings={"memory": {"generate": {"phase_two_max_turns": 1}}},
    )
    agent = runtime.agent(
        name="main", tools=runtime.tools, model=ScriptedModel([[assistant_message("result")]])
    )
    result = await Runner.run(
        agent, "task", session=binding.history, run_config=await runtime.run_config()
    )
    await runtime.capture_result(result, agent=agent)
    phases = iter(
        [
            ScriptedModel(
                [
                    [
                        assistant_message(
                            json.dumps(
                                {
                                    "rollout_slug": "limit",
                                    "rollout_summary": "summary",
                                    "raw_memory": "raw memory",
                                }
                            )
                        )
                    ]
                ]
            ),
            ScriptedModel([[function_call("read_file", {"path": "sample.txt"}, call_id="read")]]),
        ]
    )
    patch_provider(monkeypatch, lambda **_: next(phases))
    with pytest.raises(MemoryGenerationError):
        await runtime.aclose()
    assert runtime.memory.error == "MaxTurnsExceeded"
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        await resumed.prepare()
        session = await resumed.workspace.start()
        from agents.sandbox.errors import WorkspaceReadNotFoundError

        with pytest.raises(WorkspaceReadNotFoundError):
            await session.read("memories/phase_two_selection.json")
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["plain", "stream", "stream-json"])
async def test_cancelled_main_run_is_recorded_after_sdk_settlement(binding, monkeypatch, mode):
    import asyncio
    from unittest.mock import AsyncMock

    from koder_agent.core.scheduler import AgentScheduler

    binding.settings.write_text(
        json.dumps(
            {
                "sandbox": {
                    "enabled": True,
                    "backend": "unix-local",
                    "networkAccess": True,
                    "memory": True,
                }
            }
        )
    )
    entered = asyncio.Event()

    class BlockingModel(ScriptedModel):
        async def get_response(self, *args, **kwargs):
            entered.set()
            await asyncio.Event().wait()

        async def stream_response(self, *args, **kwargs):
            entered.set()
            await asyncio.Event().wait()
            yield  # This stream is cancelled before it produces an event.

    patch_provider(monkeypatch, lambda **_: BlockingModel())
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    scheduler = AgentScheduler(
        session_id=f"memory-cancel-{mode}",
        project_root=binding.origin,
        permission_service=binding.permissions,
        approver=AsyncMock(return_value=True),
        streaming=mode != "plain",
    )
    try:
        operation = (
            scheduler.handle_stream_json("cancelled task", on_event=lambda _: None)
            if mode == "stream-json"
            else scheduler.handle("cancelled task", render_output=False)
        )
        task = asyncio.create_task(operation)
        await asyncio.wait_for(entered.wait(), 15)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await scheduler._await_cancelled_stream_settlement()
        memory = scheduler.sandbox.memory
        assert len(memory.pending) == 1
        session = await scheduler.sandbox.workspace.start()
        with await session.read("sessions/" + next(iter(memory.pending.values()))) as stream:
            payload = json.loads(stream.read())
        assert payload["terminal_metadata"]["terminal_state"] == "cancelled"
    finally:
        patch_provider(
            monkeypatch,
            lambda **_: ScriptedModel(
                [
                    [
                        assistant_message(
                            json.dumps(
                                {"rollout_slug": "", "rollout_summary": "", "raw_memory": ""}
                            )
                        )
                    ]
                ]
            ),
        )
        await scheduler.cleanup()


@pytest.mark.asyncio
async def test_two_phase_generation_closes_to_snapshot_and_next_run_reads_memory(
    binding, monkeypatch
):
    root = binding.runtime.data_root / "memory"
    settings = {
        "memory": {"conversationId": "project conversation", "generate": {"phase_two_max_turns": 4}}
    }
    runtime = await new_runtime(binding, data_root=root, settings=settings)
    try:
        main = runtime.agent(
            name="main",
            model=ScriptedModel([[assistant_message("Use isolated tests")]]),
            tools=runtime.tools,
        )
        result = await Runner.run(
            main,
            "Remember the test boundary",
            session=binding.history,
            run_config=await runtime.run_config(),
        )
        await runtime.capture_result(result, agent=main)
        session = await runtime.workspace.start()
        memory_root = Path(session.state.manifest.root) / "memories"
        summary = memory_root / "memory_summary.md"
        memory = memory_root / "MEMORY.md"
        extracted = json.dumps(
            {
                "rollout_slug": "test-boundary",
                "rollout_summary": "Use the installed isolated runner.",
                "raw_memory": "User tests with scripts/test.sh.",
            }
        )
        phase_one = ScriptedModel([[assistant_message(extracted)]])
        phase_two = ScriptedModel(
            [
                [
                    function_call("read_file", {"path": str(summary)}, call_id="summary-read"),
                    function_call("read_file", {"path": str(memory)}, call_id="memory-read"),
                ],
                [
                    function_call(
                        "apply_patch",
                        {
                            "patch": f"*** Begin Patch\n*** Update File: {summary}\n@@\n+Use the installed isolated test runner.\n*** Update File: {memory}\n@@\n+Run bash scripts/test.sh for regression checks.\n*** End Patch\n"
                        },
                        call_id="consolidate",
                    )
                ],
                [assistant_message("Consolidated memory")],
            ]
        )
        phases = iter([phase_one, phase_two])
        patch_provider(monkeypatch, lambda **_: next(phases))
        await runtime.aclose()
        phase_one.assert_complete()
        phase_two.assert_complete()
        assert "Done!" in str(phase_two.last_call.input)
        assert not Path(session.state.manifest.root).exists()
        assert runtime.memory.status == "generated"
        saved = json.loads((root / "state.json").read_text())
        assert saved["memory_state"]["pending"] == {}
        assert saved["status"] == "closed"
        resumed = await ManagedSandbox.from_settings(
            origin=binding.origin,
            history=binding.history,
            allowed_tools=[type("Tool", (), {"name": name})() for name in runtime.allowed],
            data_root=root,
        )
        try:
            await resumed.prepare()
            assert "Use the installed isolated test runner." in await resumed.memory.instructions()
            restored = await resumed.workspace.start()
            files = await restored.ls("sessions")
            assert len(files) == 1
            with await restored.read(files[0].path) as stream:
                payload = json.loads(stream.read())
            assert payload["conversation_id"] == "project conversation"
            assert payload["terminal_metadata"]["terminal_state"] == "completed"
            with await restored.read("memories/phase_two_selection.json") as stream:
                assert len(json.load(stream)["selected"]) == 1
        finally:
            await resumed.aclose()
    finally:
        await runtime.aclose()
