from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agents import Agent, Runner
from agents.testing import ScriptedModel, assistant_message, function_call

from koder_agent.core.scheduler import AgentScheduler
from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.harness.sandbox.run_state import CONTINUE_SANDBOX_RUN
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox.sessions import SandboxSessionError
from tests.harness.sandbox.test_recovery import new_runtime
from tests.harness.sandbox.test_sdk_binding import binding as binding


def patch_provider(monkeypatch, model_factory):
    from koder_agent.agentic import agent as factory
    from koder_agent.harness.config.schema import RuntimeConfig
    from koder_agent.mcp import MCPServerSet

    monkeypatch.setattr(
        factory, "load_mcp_servers", AsyncMock(side_effect=lambda **_: MCPServerSet())
    )
    monkeypatch.setattr(factory, "get_config", lambda: RuntimeConfig())
    monkeypatch.setattr(
        factory,
        "get_model_client_snapshot",
        lambda *_: {
            "model_name": "gpt-4.1",
            "native_openai": True,
            "context_window": 128000,
            "max_output_tokens": 1024,
            "api_key": "synthetic",
            "base_url": "http://127.0.0.1:1/v1",
        },
    )
    monkeypatch.setattr(factory, "PreflightOpenAIResponsesModel", model_factory)


def agent_for(runtime, steps):
    model = ScriptedModel(steps)
    return runtime.agent(name="run-state-fixture", model=model, tools=runtime.tools)


async def paused_command(binding):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "pause",
        settings={
            "deferredTools": ["exec_command"],
        },
    )
    agent = agent_for(
        runtime,
        [
            [
                function_call(
                    "exec_command", {"cmd": "printf executed >> effect.txt"}, call_id="first-effect"
                )
            ]
        ],
    )
    result = await Runner.run(
        agent, "make an effect", session=binding.history, run_config=await runtime.run_config()
    )
    assert result.interruptions
    notice = await runtime.capture_result(result, agent=agent)
    assert "paused for approval" in notice
    assert await runtime.files._read_bytes("repo/effect.txt") is None
    return runtime, runtime.pending_run.data["approvals"][0]["id"]


@pytest.mark.asyncio
async def test_sdk_pause_survives_close_and_approval_executes_once_in_new_session(binding):
    runtime, approval_id = await paused_command(binding)
    await runtime.aclose()
    history = EnhancedSQLiteSession(binding.history.session_id, db_path=binding.history.db_path)
    resumed = await ManagedSandbox.from_settings(
        origin=binding.origin,
        history=history,
        data_root=runtime.data_root,
        allowed_tools=[SimpleNamespace(name=name) for name in runtime.allowed],
    )
    try:
        await resumed.save_run_decision(approval_id, True)
        agent = agent_for(resumed, [[assistant_message("finished")]])
        state = await resumed.resume_input(agent)
        result = await Runner.run(
            agent, state, session=history, run_config=await resumed.run_config(advance=False)
        )
        assert result.final_output == "finished"
        assert await resumed.files._read_bytes("repo/effect.txt") == b"executed"
        await resumed.capture_result(result, agent=agent)
        assert resumed.pending_run is None
        with pytest.raises(SandboxSessionError, match="no paused"):
            await resumed.resume_input(agent)
        assert await resumed.files._read_bytes("repo/effect.txt") == b"executed"
    finally:
        await resumed.aclose()
        history.close()


@pytest.mark.asyncio
async def test_rejected_paused_tool_does_not_execute(binding):
    runtime, approval_id = await paused_command(binding)
    try:
        await runtime.save_run_decision(approval_id, False)
        agent = agent_for(runtime, [[assistant_message("rejection handled")]])
        state = await runtime.resume_input(agent)
        result = await Runner.run(
            agent,
            state,
            session=binding.history,
            run_config=await runtime.run_config(advance=False),
        )
        assert "user rejected" in json.dumps(result.to_input_list()).lower()
        assert await runtime.files._read_bytes("repo/effect.txt") is None
        await runtime.capture_result(result, agent=agent)
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_resumed_patch_retains_read_evidence_without_changing_host(binding):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "patch",
        settings={"deferredTools": ["apply_patch"]},
    )
    patch = "*** Begin Patch\n*** Update File: sample.txt\n@@\n-before\n+after\n*** End Patch\n"
    agent = agent_for(
        runtime,
        [
            [function_call("read_file", {"path": "sample.txt"}, call_id="read-before")],
            [function_call("apply_patch", {"patch": patch}, call_id="patch-after")],
        ],
    )
    result = await Runner.run(
        agent, "edit sample", session=binding.history, run_config=await runtime.run_config()
    )
    await runtime.capture_result(result, agent=agent)
    approval_id = runtime.pending_run.data["approvals"][0]["id"]
    await runtime.aclose()
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        await resumed.save_run_decision(approval_id, True)
        agent = agent_for(resumed, [[assistant_message("patched")]])
        result = await Runner.run(
            agent,
            await resumed.resume_input(agent),
            session=binding.history,
            run_config=await resumed.run_config(advance=False),
        )
        assert await resumed.files._read_bytes("repo/sample.txt") == b"after\n"
        assert (binding.origin / "sample.txt").read_text() == "before\n"
        await resumed.capture_result(result, agent=agent)
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_changed_history_and_unsettled_execution_cannot_replay_pending_call(binding):
    runtime, approval_id = await paused_command(binding)
    try:
        await runtime.save_run_decision(approval_id, True)
        agent = agent_for(runtime, [])
        await binding.history.add_items([{"role": "user", "content": "different history"}])
        with pytest.raises(SandboxSessionError, match="history changed"):
            await runtime.resume_input(agent)
        await binding.history.pop_item()
        await runtime.resume_input(agent)
        with pytest.raises(SandboxSessionError, match="did not settle"):
            await runtime.resume_input(agent)
        assert await runtime.files._read_bytes("repo/effect.txt") is None
    finally:
        await runtime.aclose()
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        assert not resumed.pending_run.resumable
        with pytest.raises(SandboxSessionError, match="did not settle"):
            await resumed.resume_input(agent_for(resumed, []))
        await resumed.discard_run()
        assert resumed.pending_run is None
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_sdk_approval_does_not_override_current_permission_denial(binding):
    runtime, approval_id = await paused_command(binding)
    try:
        await runtime.save_run_decision(approval_id, True)
        binding.permissions.rules = {"run_shell": {"deny": ["*"]}}
        agent = agent_for(runtime, [[assistant_message("denial handled")]])
        result = await Runner.run(
            agent,
            await runtime.resume_input(agent),
            session=binding.history,
            run_config=await runtime.run_config(advance=False),
        )
        assert await runtime.files._read_bytes("repo/effect.txt") is None
        assert "denied" in json.dumps(result.to_input_list()).lower()
        await runtime.capture_result(result, agent=agent)
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_exact_sdk_approval_does_not_require_another_workspace_prompt_or_allow_host_export(
    binding,
):
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    runtime, approval_id = await paused_command(binding)
    binding.permissions.mode = PermissionMode.DEFAULT
    calls = []

    async def deny(tool, arguments, decision):
        calls.append(tool)
        return False

    token = set_tool_permission_context(binding.permissions, approver=deny)
    try:
        await runtime.save_run_decision(approval_id, True)
        agent = agent_for(runtime, [[assistant_message("approved effect finished")]])
        result = await Runner.run(
            agent,
            await runtime.resume_input(agent),
            session=binding.history,
            run_config=await runtime.run_config(advance=False),
        )
        assert await runtime.files._read_bytes("repo/effect.txt") == b"executed"
        assert calls == []
        await runtime.capture_result(result, agent=agent)
        with pytest.raises(PermissionError):
            await runtime.export(["effect.txt"])
        assert calls == ["write_file"]
        assert not (binding.origin / "effect.txt").exists()
    finally:
        reset_tool_permission_context(token)
        await runtime.aclose()


@pytest.mark.asyncio
async def test_paused_result_has_machine_readable_status_and_is_not_acknowledged_as_a_completed_job(
    binding, capsys
):
    from koder_agent.harness.session_flow import (
        _print_json_output,
        _SchedulerState,
        _UnsuccessfulTurnError,
    )

    rows = [{"id": "test-1", "tool": "exec_command", "arguments": "{}"}]
    scheduler = SimpleNamespace(
        session=binding.history,
        _last_turn_paused=True,
        _last_sandbox_approvals=rows,
        _last_turn_errored=False,
        _last_turn_cancelled=False,
        handle=AsyncMock(return_value="paused"),
    )
    assert await _print_json_output(scheduler=scheduler, result="paused", output_format="json") == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "paused"
    assert output["approvals"] == rows
    dispatcher = _SchedulerState(SimpleNamespace(), scheduler)
    with pytest.raises(_UnsuccessfulTurnError):
        await dispatcher.dispatch_handle("do work", require_success=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("plain", "stream", "stream-json"))
@pytest.mark.parametrize("skill_batch", [False, True])
async def test_main_scheduler_persists_and_resumes_paused_tool_in_all_output_modes(
    binding, monkeypatch, mode, skill_batch
):
    from koder_agent.agentic import agent as factory
    from koder_agent.harness.config.schema import RuntimeConfig
    from koder_agent.mcp import MCPServerSet

    binding.settings.write_text(
        json.dumps(
            {
                "sandbox": {
                    "enabled": True,
                    "backend": "unix-local",
                    "networkAccess": True,
                    "deferredTools": ["exec_command"],
                    **(
                        {
                            "skills": {
                                "skills": [
                                    {
                                        "name": "ordered",
                                        "description": "Load before execution",
                                        "content": "---\nname: ordered\ndescription: Load before execution\nallowed-tools: [read_file]\n---\nRead the instructions before any work.",
                                    }
                                ]
                            }
                        }
                        if skill_batch
                        else {}
                    ),
                }
            }
        )
    )
    model = ScriptedModel(
        [
            [
                *(
                    [function_call("get_skill", {"skill_name": "ordered"}, call_id="skill-load")]
                    if skill_batch
                    else []
                ),
                function_call(
                    "exec_command", {"cmd": "printf once >> effect.txt"}, call_id="scheduler-effect"
                ),
            ],
            [assistant_message("effect finished")],
        ]
    )
    model.context_window = 128000
    monkeypatch.setattr(
        factory, "load_mcp_servers", AsyncMock(side_effect=lambda **_: MCPServerSet())
    )
    monkeypatch.setattr(factory, "get_config", lambda: RuntimeConfig())
    monkeypatch.setattr(
        factory,
        "get_model_client_snapshot",
        lambda *_: {
            "model_name": "gpt-4.1",
            "native_openai": True,
            "context_window": 128000,
            "max_output_tokens": 1024,
            "api_key": "synthetic",
            "base_url": "http://127.0.0.1:1/v1",
        },
    )
    monkeypatch.setattr(factory, "PreflightOpenAIResponsesModel", lambda **_: model)
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())

    async def approve(*_args):
        return True

    def create():
        return AgentScheduler(
            session_id=f"paused-scheduler-{mode}",
            project_root=binding.origin,
            permission_service=binding.permissions,
            approver=approve,
            streaming=mode != "plain",
        )

    events = []

    async def run(scheduler, text):
        if mode == "stream-json":
            return await scheduler.handle_stream_json(text, on_event=events.append)
        return await scheduler.handle(text, render_output=False)

    first = create()
    try:
        assert "paused for approval" in await run(first, "make an effect")
        assert first._last_turn_paused
        pending = first.sandbox.pending_run
        if skill_batch:
            assert "scheduler-effect" in pending.data["constraints"]["activation_blocks"]
            assert pending.data["constraints"]["skill_restrictions"]["loaded_skills"] == ["ordered"]
        history = await first.session.get_items()
        assert "paused for approval" in await run(first, "additional unaccepted input")
        assert await first.session.get_items() == history
        assert len(model.calls) == 1
        await first.sandbox.save_run_decision(pending.data["approvals"][0]["id"], True)
        assert await first.sandbox.files._read_bytes("repo/effect.txt") is None
    finally:
        await first.cleanup()

    resumed = create()
    try:
        assert "effect finished" in await run(resumed, CONTINUE_SANDBOX_RUN)
        assert not resumed._last_turn_paused
        assert resumed.sandbox.pending_run is None
        assert await resumed.sandbox.files._read_bytes("repo/effect.txt") == (
            None if skill_batch else b"once"
        )
        stored = json.dumps(await resumed.session.get_items())
        if skill_batch:
            assert "Skill activation must complete" in stored
        assert CONTINUE_SANDBOX_RUN not in stored
        assert "additional unaccepted input" not in stored
        assert stored.count("make an effect") == 1
        assert resumed.sandbox.files.checkpoint == 1
        if mode == "stream-json":
            assert any(event["type"] == "sandbox_paused" for event in events)
    finally:
        await resumed.cleanup()


@pytest.mark.asyncio
async def test_run_state_resumes_the_handoff_recipient_without_rerunning_router(binding):
    runtime = await new_runtime(
        binding,
        data_root=binding.runtime.data_root / "handoff",
        settings={"deferredTools": ["exec_command"]},
    )
    worker = runtime.agent(
        name="worker",
        tools=runtime.tools,
        model=ScriptedModel(
            [
                [
                    function_call(
                        "exec_command",
                        {"cmd": "printf worker >> handoff.txt"},
                        call_id="worker-effect",
                    )
                ]
            ]
        ),
    )
    router = Agent(
        name="router",
        handoffs=[worker],
        model=ScriptedModel([[function_call("transfer_to_worker", {}, call_id="transfer")]]),
    )
    result = await Runner.run(
        router, "delegate", session=binding.history, run_config=await runtime.run_config()
    )
    await runtime.capture_result(result, agent=router)
    approval_id = runtime.pending_run.data["approvals"][0]["id"]
    assert runtime.pending_run.data["approvals"][0]["agent"] == "worker"
    await runtime.aclose()
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        await resumed.save_run_decision(approval_id, True)
        worker = resumed.agent(
            name="worker",
            tools=resumed.tools,
            model=ScriptedModel([[assistant_message("worker finished")]]),
        )
        router_model = ScriptedModel([])
        router = Agent(name="router", handoffs=[worker], model=router_model)
        result = await Runner.run(
            router,
            await resumed.resume_input(router),
            session=binding.history,
            run_config=await resumed.run_config(advance=False),
        )
        assert result.last_agent.name == "worker"
        assert not router_model.calls
        assert await resumed.files._read_bytes("repo/handoff.txt") == b"worker"
        await resumed.capture_result(result, agent=router)
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_mcp_connection_changes_invalidate_saved_tool_decisions(binding):
    from koder_agent.mcp import MCPServerSet
    from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType

    runtime, approval_id = await paused_command(binding)
    try:
        await runtime.save_run_decision(approval_id, True)
        agent = agent_for(runtime, [])
        owner = MCPServerSet()
        owner.reconnection_managers["added"] = SimpleNamespace(
            config_ref=MCPServerConfig(
                name="added",
                transport_type=MCPServerType.HTTP,
                url="http://127.0.0.1:1/mcp",
            )
        )
        agent._koder_mcp_servers = owner
        with pytest.raises(SandboxSessionError, match="MCP connection configuration changed"):
            await runtime.resume_input(agent)
        assert await runtime.files._read_bytes("repo/effect.txt") is None
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_child_run_persists_pause_and_resumes_with_its_original_tool_ceiling(
    binding, monkeypatch
):
    from koder_agent.harness.agents import service as service_module
    from koder_agent.harness.agents.definitions import AgentDefinition
    from koder_agent.harness.sandbox.run_state import PausedSandboxRun
    from koder_agent.tools import get_all_tools

    binding.settings.write_text(
        json.dumps(
            {
                "sandbox": {
                    "enabled": True,
                    "backend": "unix-local",
                    "networkAccess": True,
                    "deferredTools": ["exec_command"],
                }
            }
        )
    )
    scripts = iter(
        (
            [
                [
                    function_call(
                        "exec_command",
                        {"cmd": "printf child-once >> child.txt"},
                        call_id="child-effect",
                    )
                ]
            ],
            [[assistant_message("child finished")]],
        )
    )
    patch_provider(monkeypatch, lambda **_: ScriptedModel(next(scripts)))
    monkeypatch.setattr(service_module, "_deny_approver", AsyncMock(return_value=True))
    definition = AgentDefinition(
        agent_type="general-purpose", when_to_use="test", system_prompt="test", source="built-in"
    )
    result = await service_module._execute_agent_run(
        agent_definition=definition,
        prompt="child task",
        session_id="durable-child",
        seed_items=None,
        cwd=str(binding.origin),
        permission_service=binding.permissions,
    )
    assert isinstance(result, PausedSandboxRun)
    assert "paused" in result
    history = EnhancedSQLiteSession("durable-child")
    runtime = await ManagedSandbox.from_settings(
        origin=binding.origin, history=history, allowed_tools=get_all_tools()
    )
    try:
        assert "agent_tool" not in runtime.allowed
        assert await history.get_agent() == "general-purpose"
        approval_id = runtime.pending_run.data["approvals"][0]["id"]
        await runtime.save_run_decision(approval_id, True)
    finally:
        await runtime.aclose()
        history.close()
    result = await service_module._execute_agent_run(
        agent_definition=definition,
        prompt=CONTINUE_SANDBOX_RUN,
        session_id="durable-child",
        seed_items=None,
        cwd=str(binding.origin),
        permission_service=binding.permissions,
    )
    assert result == "child finished"
    history = EnhancedSQLiteSession("durable-child")
    runtime = await ManagedSandbox.from_settings(
        origin=binding.origin, history=history, allowed_tools=get_all_tools()
    )
    try:
        assert runtime.pending_run is None
        await runtime.prepare()
        assert await runtime.files._read_bytes("repo/child.txt") == b"child-once"
    finally:
        await runtime.aclose()
        history.close()


@pytest.mark.asyncio
async def test_background_agent_pause_is_not_recorded_as_completed(binding):
    from koder_agent.harness.agents.definitions import AgentDefinition
    from koder_agent.harness.agents.service import AgentService
    from koder_agent.harness.sandbox.run_state import PausedSandboxRun

    service = AgentService(output_root=binding.origin / "agent-records")
    definition = AgentDefinition(
        agent_type="test-child", when_to_use="test", system_prompt="test", source="built-in"
    )

    async def pause(**kwargs):
        return PausedSandboxRun("Awaiting a saved decision", session_id=kwargs["session_id"])

    async def finish(**_kwargs):
        return "finished"

    try:
        record = await service.launch_background(
            agent_definition=definition,
            prompt="task",
            description="task",
            cwd=binding.origin,
            executor=pause,
        )
        paused = await service.wait(record.id)
        assert paused.state == "awaiting_approval"
        assert "Awaiting approval" in paused.summary
        await service.resume_background(
            agent_id=record.id,
            agent_definition=definition,
            prompt=CONTINUE_SANDBOX_RUN,
            cwd=binding.origin,
            executor=finish,
        )
        finished = await service.wait(record.id)
        assert finished.state == "completed"
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_unknown_snapshot_does_not_discard_a_paused_workflow(binding):
    runtime, _ = await paused_command(binding)
    await runtime.aclose()
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        pending = resumed.pending_run
        before = (runtime.data_root / "state.json").read_bytes()
        with pytest.raises(SandboxSessionError, match="unknown snapshot"):
            await resumed.recover("not-a-snapshot")
        assert resumed.pending_run is pending
        assert resumed.workspace is None
        assert (runtime.data_root / "state.json").read_bytes() == before
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ("continue", "fresh", "discard-run", "snapshot"))
async def test_extra_command_arguments_do_not_execute_or_discard_current_workflow(binding, command):
    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler

    runtime = object()
    scheduler = SimpleNamespace(
        sandbox=runtime, handle=AsyncMock(), close_sandbox=AsyncMock(), reset_agent=AsyncMock()
    )
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    assert (await handler._execute_sandbox(scheduler, [command, "another-session"])).startswith(
        "Usage:"
    )
    assert scheduler.sandbox is runtime
    scheduler.handle.assert_not_awaited()
    scheduler.close_sandbox.assert_not_awaited()
    scheduler.reset_agent.assert_not_awaited()
