from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from agents import ModelSettings, Runner
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call
from openai.types.responses import Response, ResponseCompletedEvent

from koder_agent.harness.memory.compact import compactable_session_items, replayable_session_items
from koder_agent.harness.prompt_context import InitialContext, assemble_user_turn, prepare_user_turn
from tests.harness.sandbox.test_recovery import new_runtime
from tests.harness.sandbox.test_sdk_binding import binding as binding

MARKER = {"type": "compaction", "id": "cmp_fixture", "encrypted_content": "opaque-compacted-state"}


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_compaction_trims_same_run_input_keeps_project_and_preserves_new_read_evidence(
    binding, streamed
):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "compaction",
        settings={"compaction": {"policy": {"type": "static", "threshold": 4000}}},
    )
    turn, layout = assemble_user_turn(
        prepare_user_turn(
            "OLD_TASK_TO_COMPACT",
            initial_context=InitialContext(text="PINNED_PROJECT_INSTRUCTIONS"),
        )
    )
    await binding.history.stage_prompt_layout(layout)
    runtime.compaction.stage_layout(layout)
    runtime.compaction.todo_provider = lambda: {"role": "user", "content": "CURRENT_PINNED_PLAN"}
    first_output = [
        MARKER,
        function_call("read_file", {"path": "sample.txt"}, call_id="read-after-marker"),
    ]
    first_step = first_output
    if streamed:
        response = Response(
            id="resp_compaction",
            created_at=0,
            model="fixture",
            object="response",
            output=first_output,
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
            status="completed",
        )
        first_step = ModelStep.stream(
            [
                ResponseCompletedEvent(
                    type="response.completed", sequence_number=0, response=response
                )
            ],
            output=first_output,
        )
    model = ScriptedModel(
        [
            first_step,
            [
                function_call(
                    "apply_patch",
                    {
                        "patch": "*** Begin Patch\n*** Update File: sample.txt\n@@\n-before\n+after\n*** End Patch\n"
                    },
                    call_id="edit-after-read",
                )
            ],
            [assistant_message("done")],
        ]
    )
    agent = runtime.agent(name="compact-agent", model=model, tools=runtime.tools)
    try:
        config = await runtime.run_config()
        if streamed:
            result = Runner.run_streamed(agent, [turn], session=binding.history, run_config=config)
            async for _ in result.stream_events():
                pass
        else:
            result = await Runner.run(agent, [turn], session=binding.history, run_config=config)
        await runtime.capture_result(result, agent=agent)
        assert model.first_call.model_settings.extra_args["context_management"] == [
            {"type": "compaction", "compact_threshold": 4000}
        ]
        for call in model.calls[1:]:
            text = json.dumps(call.input)
            assert "OLD_TASK_TO_COMPACT" not in text
            assert "PINNED_PROJECT_INSTRUCTIONS" in text
            assert "CURRENT_PINNED_PLAN" in text
            assert "opaque-compacted-state" in text
        assert "Done!" in str(model.last_call.input)
        assert await runtime.files._read_bytes("repo/sample.txt") == b"after\n"
        history = await binding.history.get_items()
        assert "OLD_TASK_TO_COMPACT" in json.dumps(history)
        assert MARKER in history
        assert MARKER in replayable_session_items(history)
        assert MARKER not in compactable_session_items(history)
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_compaction_marker_and_post_marker_read_survive_deferred_patch_restart(binding):
    from koder_agent.tools.skill_context import skill_run_scope

    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "paused-compaction",
        settings={"compaction": True, "deferredTools": ["apply_patch"]},
    )
    model = ScriptedModel(
        [
            [MARKER, function_call("read_file", {"path": "sample.txt"}, call_id="read")],
            [
                function_call(
                    "apply_patch",
                    {
                        "patch": "*** Begin Patch\n*** Update File: sample.txt\n@@\n-before\n+resumed\n*** End Patch\n"
                    },
                    call_id="patch",
                )
            ],
        ]
    )
    agent = runtime.agent(name="paused-compact", model=model, tools=runtime.tools)
    with skill_run_scope() as hooks:
        result = await Runner.run(
            agent,
            "old task",
            session=binding.history,
            run_config=await runtime.run_config(),
            hooks=hooks,
        )
        await runtime.capture_result(result, agent=agent)
    assert runtime.pending_run is not None
    await runtime.save_run_decision(runtime.pending_run.data["approvals"][0]["id"], True)
    await runtime.aclose()
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        agent = resumed.agent(
            name="paused-compact",
            tools=resumed.tools,
            model=ScriptedModel([[assistant_message("done")]]),
        )
        with skill_run_scope() as hooks:
            result = await Runner.run(
                agent,
                await resumed.resume_input(agent),
                session=binding.history,
                run_config=await resumed.run_config(advance=False),
                hooks=hooks,
            )
            await resumed.capture_result(result, agent=agent)
        assert await resumed.files._read_bytes("repo/sample.txt") == b"resumed\n"
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_scheduler_preflight_uses_compacted_view_and_does_not_start_local_auto_compaction(
    binding, monkeypatch
):
    from unittest.mock import AsyncMock, Mock

    from koder_agent.core.scheduler import AgentScheduler
    from tests.harness.sandbox.test_run_state import patch_provider

    binding.settings.write_text(
        json.dumps(
            {
                "sandbox": {
                    "enabled": True,
                    "backend": "unix-local",
                    "networkAccess": True,
                    "compaction": True,
                }
            }
        )
    )
    model = ScriptedModel([[assistant_message("done")]])
    model.context_window = 128000
    patch_provider(monkeypatch, lambda **_: model)
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    scheduler = AgentScheduler(
        session_id="compact-history",
        project_root=binding.origin,
        permission_service=binding.permissions,
        approver=AsyncMock(return_value=True),
        streaming=False,
    )
    try:
        await scheduler._ensure_agent_initialized()
        old = "old-history " * 100000
        await scheduler.session.add_items(
            [{"role": "user", "content": old}, MARKER, {"role": "assistant", "content": "recent"}]
        )
        scheduler._auto_compact.should_compact = Mock(return_value=True)
        scheduler._run_auto_compact = AsyncMock(
            side_effect=AssertionError("SDK owns automatic compaction")
        )
        assert await scheduler.handle("next task", render_output=False) == "done"
        scheduler._run_auto_compact.assert_not_awaited()
        assert "old-history" not in str(model.last_call.input)
        assert old in json.dumps(await scheduler.session.get_items())
        assert await scheduler._estimate_session_tokens() < 1000
    finally:
        await scheduler.cleanup()


@pytest.mark.asyncio
async def test_manual_compact_keeps_a_saved_paused_run_unchanged_before_runtime_init(
    binding, monkeypatch
):
    from unittest.mock import AsyncMock

    from koder_agent.harness.commands import interactive

    runtime = await new_runtime(binding, settings={"deferredTools": ["exec_command"]})
    agent = runtime.agent(
        name="held",
        tools=runtime.tools,
        model=ScriptedModel(
            [[function_call("exec_command", {"cmd": "touch effect.txt"}, call_id="held-call")]]
        ),
    )
    result = await Runner.run(
        agent, "held task", session=binding.history, run_config=await runtime.run_config()
    )
    await runtime.capture_result(result, agent=agent)
    await runtime.aclose()
    from koder_agent.harness.sandbox.recovery import remembered_workspace

    assert remembered_workspace(binding.origin, binding.history.session_id) == runtime.data_root
    history = await binding.history.get_items()
    state = (runtime.data_root / "state.json").read_bytes()
    compact = AsyncMock()
    monkeypatch.setattr(interactive, "llm_compact_messages", compact)
    scheduler = SimpleNamespace(
        session=binding.history,
        sandbox=None,
        tools=[SimpleNamespace(name=name) for name in runtime.allowed],
        project_root=binding.origin,
    )
    result = await interactive.HarnessInteractiveCommandHandler(
        emit_console=False
    )._execute_compact(scheduler, [])
    assert "Cannot compact a paused sandbox workflow" in result
    compact.assert_not_awaited()
    assert await binding.history.get_items() == history
    assert (runtime.data_root / "state.json").read_bytes() == state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configuration, expected",
    [
        (True, 8100),
        (
            {
                "policy": {
                    "type": "dynamic",
                    "model_info": {"context_window": 10000},
                    "threshold": 0.5,
                }
            },
            5000,
        ),
    ],
)
async def test_compaction_policy_uses_configured_budget_or_explicit_dynamic_policy(
    binding, configuration, expected
):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "policy",
        settings={"compaction": configuration},
    )
    model = ScriptedModel([[assistant_message("done")]])
    model.context_window = 10000
    agent = runtime.agent(
        name="test", model=model, model_settings=ModelSettings(max_tokens=1000), tools=runtime.tools
    )
    try:
        await Runner.run(agent, "task", run_config=await runtime.run_config())
        assert (
            model.first_call.model_settings.extra_args["context_management"][0]["compact_threshold"]
            == expected
        )
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_known_chat_transport_rejects_sdk_compaction_before_compute(binding):
    runtime = await new_runtime(
        binding, data_root=binding.runtime.data_root / "chat", settings={"compaction": True}
    )
    model = ScriptedModel()
    model.prompt_cache_endpoint = lambda: SimpleNamespace(transport="litellm_chat")
    try:
        with pytest.raises(ValueError, match="Responses API"):
            runtime.agent(name="chat", model=model, tools=runtime.tools)
        assert runtime.workspace is None
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_compaction_pins_stay_stable_until_the_next_marker(binding):
    runtime = await new_runtime(
        binding, data_root=binding.runtime.data_root / "stable-pins", settings={"compaction": True}
    )
    try:
        runtime.compaction.todo_provider = lambda: {"role": "user", "content": "plan version one"}
        first = runtime.compaction.project(
            [{"role": "user", "content": "old"}, MARKER], observe=True
        )
        runtime.compaction.todo_provider = lambda: {"role": "user", "content": "plan version two"}
        next_input = [*first, {"role": "assistant", "content": "later work"}]
        repeated = runtime.compaction.project(next_input, observe=True)
        assert repeated[: len(first)] == first
        newer = {**MARKER, "id": "cmp_new", "encrypted_content": "new-opaque-context"}
        fresh = runtime.compaction.project([*repeated, newer], observe=True)
        assert fresh[0]["content"] == "plan version two"
        assert "plan version one" not in json.dumps(fresh)
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_litellm_responses_adapter_preserves_compaction_items_and_request_policy(
    binding, monkeypatch
):
    from litellm.types.llms.openai import ResponsesAPIResponse

    from koder_agent.agentic import agent as factory

    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "litellm-compaction",
        settings={"compaction": {"policy": {"type": "static", "threshold": 4000}}},
    )
    captured = []
    outputs = iter(
        [
            [
                MARKER,
                function_call("read_file", {"path": "sample.txt"}, call_id="read").model_dump(
                    exclude_unset=True
                ),
            ],
            [assistant_message("done").model_dump(exclude_unset=True)],
        ]
    )

    async def respond(**kwargs):
        captured.append(kwargs)
        return ResponsesAPIResponse(
            id=f"resp_{len(captured)}", created_at=1, status="completed", output=next(outputs)
        )

    monkeypatch.setattr(factory.litellm, "aresponses", respond)
    model = factory.RetryingLitellmModel(
        model="github_copilot/gpt-5.1-codex",
        api_key="synthetic",
        base_url="http://127.0.0.1:1/v1",
        context_window=128000,
    )
    agent = runtime.agent(
        name="adapter",
        model=model,
        model_settings=ModelSettings(max_tokens=1024),
        tools=runtime.tools,
    )
    try:
        result = await Runner.run(
            agent,
            "old plaintext task",
            session=binding.history,
            run_config=await runtime.run_config(),
        )
        assert result.final_output == "done"
        assert len(captured) == 2
        assert captured[0]["context_management"] == [
            {"type": "compaction", "compact_threshold": 4000}
        ]
        assert "old plaintext task" not in json.dumps(captured[1]["input"])
        assert "opaque-compacted-state" in json.dumps(captured[1]["input"])
    finally:
        await runtime.aclose()
